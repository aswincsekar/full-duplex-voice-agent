"""Single-GPU BF16 training loop for the Full-Duplex Looped Transformer PoC.

Features:
  - Weighted cross-entropy loss: 1.0 (text), 1.0 (CB0), 0.25 each (CB1, CB2, CB3)
  - Gradient accumulation, cosine LR schedule with warmup, gradient clipping
  - Native BF16 autocast on Colab L4 (or clean CPU fallback for dry runs)
  - Local-disk shard caching (/content/local_shards in Colab) to avoid Drive I/O stalls
  - Atomic checkpointing every N steps OR every 15 minutes to Google Drive / checkpoint_dir
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from model.looped_duplex import LoopedDuplexConfig, LoopedDuplexModel, build_model_from_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_cache_shards_locally(
    shard_dir: Path,
    local_cache_dir: Optional[str],
    force_cache: bool = False,
) -> Path:
    """Copy .pt shards to local SSD (/content/local_shards) when running in Colab."""
    if not local_cache_dir:
        return shard_dir

    in_colab = Path("/content").exists()
    if not (in_colab or force_cache):
        return shard_dir

    src = shard_dir.resolve()
    dst = Path(local_cache_dir).resolve()
    if src == dst:
        return src

    dst.mkdir(parents=True, exist_ok=True)
    pt_files = sorted(src.glob("*.pt"))
    if not pt_files:
        return src

    copied = 0
    for fpath in pt_files:
        target = dst / fpath.name
        if not target.exists() or target.stat().st_size != fpath.stat().st_size:
            shutil.copy2(fpath, target)
            copied += 1

    manifest = src / "shard_manifest.json"
    if manifest.exists():
        shutil.copy2(manifest, dst / manifest.name)

    print(
        f"[ShardCache] Cached {len(pt_files)} shard(s) ({copied} copied, "
        f"{len(pt_files) - copied} up-to-date) -> {dst}"
    )
    return dst


class DuplexShardDataset(Dataset):
    """Sliding-window dataset over Mimi-tokenized stereo .pt shards."""

    def __init__(
        self,
        shard_paths: List[Path],
        seq_len: int = 250,
        window_stride: int = 62,
    ) -> None:
        super().__init__()
        assert shard_paths, "No shard files found for dataset"
        self.seq_len = seq_len
        self.clips: List[Dict[str, torch.Tensor]] = []
        self.windows: List[Tuple[int, int]] = []
        self.meta: Dict[str, Any] = {}

        for sp in sorted(shard_paths):
            payload = torch.load(sp, map_location="cpu", weights_only=False)
            if not self.meta:
                self.meta = {
                    "text_pad_id": int(payload["text_pad_id"]),
                    "text_bos_id": int(payload["text_bos_id"]),
                    "text_vocab_size": int(payload["text_vocab_size"]),
                    "num_codebooks": int(payload["num_codebooks"]),
                    "audio_vocab_size": int(payload["audio_vocab_size"]),
                }
            for clip in payload["clips"]:
                user_codes = clip["user_codes"].to(torch.long)
                asst_codes = clip["asst_codes"].to(torch.long)
                asst_text = clip["asst_text"].to(torch.long)
                T = user_codes.shape[0]
                assert asst_codes.shape == user_codes.shape
                assert asst_text.shape == (T,)

                clip_idx = len(self.clips)
                self.clips.append(
                    {
                        "user_codes": user_codes,
                        "asst_codes": asst_codes,
                        "asst_text": asst_text,
                    }
                )

                if T <= seq_len:
                    self.windows.append((clip_idx, 0))
                else:
                    starts = list(range(0, T - seq_len + 1, window_stride))
                    if starts[-1] != T - seq_len:
                        starts.append(T - seq_len)
                    for st in starts:
                        self.windows.append((clip_idx, st))

        self.text_pad_id = self.meta["text_pad_id"]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        clip_idx, start = self.windows[idx]
        clip = self.clips[clip_idx]
        u = clip["user_codes"][start : start + self.seq_len]
        a = clip["asst_codes"][start : start + self.seq_len]
        t = clip["asst_text"][start : start + self.seq_len]

        cur_len = u.shape[0]
        if cur_len < self.seq_len:
            pad_len = self.seq_len - cur_len
            # Pad short clips cleanly with silence-like zero codes and <TEXT_PAD>
            u = torch.cat([u, u[-1:].expand(pad_len, -1)], dim=0)
            a = torch.cat([a, a[-1:].expand(pad_len, -1)], dim=0)
            t = torch.cat(
                [t, torch.full((pad_len,), self.text_pad_id, dtype=torch.long)],
                dim=0,
            )

        assert u.shape == (self.seq_len, 4)
        assert a.shape == (self.seq_len, 4)
        assert t.shape == (self.seq_len,)
        return {"user_audio": u, "asst_audio": a, "asst_text": t}


def cosine_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def save_checkpoint_atomic(
    path: Path,
    model: LoopedDuplexModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    cfg: Dict[str, Any],
) -> None:
    """Write checkpoint to a temporary file and atomically replace target (Drive-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_config": dataclasses.asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_config": cfg,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    print(f"[Checkpoint] Saved step {step} -> {path}")


@torch.no_grad()
def evaluate_validation(
    model: LoopedDuplexModel,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    loss_weights: Dict[str, float],
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    count = 0
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (device.type == "cuda" and use_bf16)
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )
    for batch in val_loader:
        user_audio = batch["user_audio"].to(device, non_blocking=True)
        asst_audio = batch["asst_audio"].to(device, non_blocking=True)
        asst_text = batch["asst_text"].to(device, non_blocking=True)
        with autocast_ctx:
            outputs = model(user_audio, asst_audio, asst_text)
            _, metrics = model.compute_loss(outputs, asst_audio, asst_text, loss_weights=loss_weights)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v
        count += 1
    model.train()
    return {k: v / max(1, count) for k, v in totals.items()}


def train(
    config_path: str,
    shard_dir_override: Optional[str] = None,
    checkpoint_dir_override: Optional[str] = None,
    max_steps_override: Optional[int] = None,
    resume_path: Optional[str] = None,
    device_override: Optional[str] = None,
    force_local_cache: bool = False,
) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg.get("seed", 42)))

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    loss_weights = dict(cfg["loss"])

    device_pref = device_override or str(train_cfg.get("device", "auto"))
    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_pref)

    use_bf16 = bool(train_cfg.get("bf16", True)) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[Train] Device: {device} | BF16: {use_bf16}")

    # Shard caching (Colab local SSD vs Drive)
    raw_shard_dir = Path(shard_dir_override or data_cfg["shard_dir"])
    active_shard_dir = maybe_cache_shards_locally(
        shard_dir=raw_shard_dir,
        local_cache_dir=data_cfg.get("local_cache_dir"),
        force_cache=force_local_cache,
    )

    train_shards = sorted(active_shard_dir.glob("train_shard_*.pt"))
    val_shards = sorted(active_shard_dir.glob("val_shard_*.pt"))
    assert train_shards, f"No train_shard_*.pt found in {active_shard_dir}"

    seq_len = int(data_cfg.get("seq_len", 250))
    window_stride = int(data_cfg.get("window_stride", 62))
    batch_size = int(train_cfg.get("batch_size", 4))
    num_workers = int(train_cfg.get("num_workers", 2)) if device.type == "cuda" else 0

    train_ds = DuplexShardDataset(train_shards, seq_len=seq_len, window_stride=window_stride)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = None
    if val_shards:
        val_ds = DuplexShardDataset(val_shards, seq_len=seq_len, window_stride=seq_len)
        val_loader = DataLoader(
            val_ds,
            batch_size=min(batch_size, len(val_ds)),
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )

    print(
        f"[Train] Loaded {len(train_ds)} train windows from {len(train_shards)} shard(s) "
        f"(val windows: {len(val_loader.dataset) if val_loader else 0})"
    )

    model = build_model_from_config(cfg).to(device)
    # Verify shard text vocab matches model config
    assert train_ds.meta["text_vocab_size"] == model.config.text_vocab_size, (
        f"Shard text_vocab_size ({train_ds.meta['text_vocab_size']}) != "
        f"model text_vocab_size ({model.config.text_vocab_size})"
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Train] Model parameters: {total_params / 1e6:.2f}M total "
        f"({trainable_params / 1e6:.2f}M trainable) | "
        f"core_layers={model.config.num_core_layers} x loops={model.config.num_loops} "
        f"(effective depth={model.config.num_core_layers * model.config.num_loops})"
    )

    base_lr = float(train_cfg.get("learning_rate", 3e-4))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    betas = tuple(train_cfg.get("betas", [0.9, 0.95]))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    grad_accum = int(train_cfg.get("grad_accum_steps", 4))
    warmup_steps = int(train_cfg.get("warmup_steps", 50))
    max_steps = int(max_steps_override or train_cfg.get("max_steps", 1000))
    log_every = int(train_cfg.get("log_every_steps", 10))
    eval_every = int(train_cfg.get("eval_every_steps", 100))
    save_every_steps = int(train_cfg.get("save_every_steps", 200))
    save_every_sec = float(train_cfg.get("save_every_minutes", 15.0)) * 60.0

    ckpt_dir = Path(checkpoint_dir_override or train_cfg.get("checkpoint_dir", "artifacts/checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        betas=betas,
        weight_decay=weight_decay,
    )

    start_step = 0
    best_val_loss = float("inf")
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[Train] Resumed from {resume_path} at step {start_step}")

    model.train()
    data_iter = iter(train_loader)
    last_save_time = time.monotonic()
    t0 = time.monotonic()

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    for step in range(start_step + 1, max_steps + 1):
        lr = cosine_lr(step - 1, max_steps, warmup_steps, base_lr, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_metrics: Dict[str, float] = {}

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            user_audio = batch["user_audio"].to(device, non_blocking=True)
            asst_audio = batch["asst_audio"].to(device, non_blocking=True)
            asst_text = batch["asst_text"].to(device, non_blocking=True)

            with autocast_ctx:
                outputs = model(user_audio, asst_audio, asst_text)
                loss, metrics = model.compute_loss(
                    outputs, asst_audio, asst_text, loss_weights=loss_weights
                )
                scaled_loss = loss / float(grad_accum)

            assert torch.isfinite(scaled_loss), f"Non-finite loss at step {step}: {metrics}"
            scaled_loss.backward()

            for k, v in metrics.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
        optimizer.step()

        if step == 1 or step % log_every == 0 or step == max_steps:
            elapsed = time.monotonic() - t0
            print(
                f"step {step:5d}/{max_steps} | lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                f"tot {accum_metrics['loss_total']:.4f} | txt {accum_metrics['loss_text']:.4f} | "
                f"cb0 {accum_metrics['loss_cb0']:.4f} | "
                f"cb1-3 ({accum_metrics['loss_cb1']:.3f}/{accum_metrics['loss_cb2']:.3f}/{accum_metrics['loss_cb3']:.3f}) | "
                f"{elapsed:.1f}s"
            )

        if val_loader is not None and (step % eval_every == 0 or step == max_steps):
            val_metrics = evaluate_validation(model, val_loader, device, use_bf16, loss_weights)
            print(
                f"  [VAL step {step}] tot {val_metrics['loss_total']:.4f} | "
                f"txt {val_metrics['loss_text']:.4f} | cb0 {val_metrics['loss_cb0']:.4f}"
            )
            if val_metrics["loss_total"] < best_val_loss:
                best_val_loss = val_metrics["loss_total"]
                save_checkpoint_atomic(ckpt_dir / "best.pt", model, optimizer, step, best_val_loss, cfg)

        now = time.monotonic()
        due_step = (step % save_every_steps == 0) or (step == max_steps)
        due_time = (now - last_save_time) >= save_every_sec
        if due_step or due_time:
            save_checkpoint_atomic(ckpt_dir / "latest.pt", model, optimizer, step, best_val_loss, cfg)
            if due_step:
                save_checkpoint_atomic(
                    ckpt_dir / f"step_{step:06d}.pt", model, optimizer, step, best_val_loss, cfg
                )
            last_save_time = now

    latest_ckpt = ckpt_dir / "latest.pt"
    print(f"\nTraining complete! Latest checkpoint: {latest_ckpt}")
    return latest_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Full-Duplex Looped Transformer PoC.")
    parser.add_argument("--config", type=str, default="configs/poc_150m.yaml")
    parser.add_argument("--shard_dir", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--force_local_cache",
        action="store_true",
        help="Copy shards to local_cache_dir even outside Colab.",
    )
    args = parser.parse_args()

    train(
        config_path=args.config,
        shard_dir_override=args.shard_dir,
        checkpoint_dir_override=args.checkpoint_dir,
        max_steps_override=args.max_steps,
        resume_path=args.resume,
        device_override=args.device,
        force_local_cache=args.force_local_cache,
    )


if __name__ == "__main__":
    main()
