"""Option B Training Loop: Continuous Speech Encoder + Frozen Looped Text LLM.

Key features:
  - Keeps LLM backbone weights + pretrained vocabulary embeddings/head 100% frozen
    (only trains AudioProjector, speaking_state_emb, loop_step_embeddings, optional
    rank-8 loop LoRAs, and the 3 special control tokens <PAD>/<BOS>/<STOP>).
  - Optional closed-form Ridge regression warm-start of AudioProjector into the frozen
    LLM's embedding space BEFORE any gradient updates (`ridge_init: true`).
  - Single-GPU BF16 training on Colab L4, local SSD shard cache, atomic Drive checkpointing.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from model.duplex_text_core import LoopedTextDuplexModel, build_option_b_model
from train import cosine_lr, maybe_cache_shards_locally, set_seed


class OptionBFeatureDataset(Dataset):
    """Sliding-window dataset over continuous 12.5 Hz encoder feature shards."""

    def __init__(
        self,
        shard_paths: List[Path],
        seq_len: int = 250,
        window_stride: int = 62,
    ) -> None:
        super().__init__()
        assert shard_paths, "No Option B shard files found"
        self.seq_len = seq_len
        self.clips: List[Dict[str, torch.Tensor]] = []
        self.windows: List[Tuple[int, int]] = []
        self.meta: Dict[str, Any] = {}

        for sp in sorted(shard_paths):
            payload = torch.load(sp, map_location="cpu", weights_only=False)
            if not self.meta:
                self.meta = {
                    "d_enc": int(payload["d_enc"]),
                    "base_vocab_size": int(payload["base_vocab_size"]),
                    "text_pad_id": int(payload["text_pad_id"]),
                    "text_bos_id": int(payload["text_bos_id"]),
                    "text_stop_id": int(payload["text_stop_id"]),
                    "total_vocab_size": int(payload["total_vocab_size"]),
                }
            for clip in payload["clips"]:
                feats = clip["user_feats"].to(torch.float32)  # [T, d_enc]
                asst_text = clip["asst_text"].to(torch.long)  # [T]
                speaking = clip["asst_speaking_state"].to(torch.long)  # [T]
                user_text = clip.get(
                    "user_text",
                    torch.full_like(asst_text, self.meta["text_pad_id"]),
                ).to(torch.long)

                T = feats.shape[0]
                assert asst_text.shape == (T,)
                assert speaking.shape == (T,)

                clip_idx = len(self.clips)
                self.clips.append(
                    {
                        "user_feats": feats,
                        "asst_text": asst_text,
                        "asst_speaking_state": speaking,
                        "user_text": user_text,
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
        feats = clip["user_feats"][start : start + self.seq_len]
        asst_text = clip["asst_text"][start : start + self.seq_len]
        speaking = clip["asst_speaking_state"][start : start + self.seq_len]

        cur_len = feats.shape[0]
        if cur_len < self.seq_len:
            pad_len = self.seq_len - cur_len
            feats = torch.cat([feats, torch.zeros((pad_len, feats.shape[1]), dtype=feats.dtype)], dim=0)
            asst_text = torch.cat(
                [asst_text, torch.full((pad_len,), self.text_pad_id, dtype=torch.long)], dim=0
            )
            speaking = torch.cat([speaking, torch.zeros((pad_len,), dtype=torch.long)], dim=0)

        return {
            "user_feats": feats,
            "asst_text": asst_text,
            "asst_speaking_state": speaking,
        }

    def collect_ridge_pairs(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Gather (audio_feat, token_id) pairs across train clips for closed-form Ridge projector init."""
        xs: List[torch.Tensor] = []
        toks: List[torch.Tensor] = []
        base_vocab = self.meta["base_vocab_size"]

        # Prefer aligned user spoken tokens; fall back to assistant tokens if user_text wasn't aligned
        for key in ("user_text", "asst_text"):
            xs.clear()
            toks.clear()
            for clip in self.clips:
                t_ids = clip[key]
                valid = (t_ids >= 0) & (t_ids < base_vocab)
                if valid.any():
                    xs.append(clip["user_feats"][valid])
                    toks.append(t_ids[valid])
            if xs:
                return torch.cat(xs, dim=0), torch.cat(toks, dim=0)
        return None, None


def save_option_b_checkpoint_atomic(
    path: Path,
    model: LoopedTextDuplexModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    cfg: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    # Save only trainable weights + metadata when backbone is frozen to keep checkpoints tiny (~5-15 MB),
    # or full state dict if unfrozen. Always include full_state_dict flag for clean loading.
    if model.config.freeze_backbone:
        trainable_keys = {name for name, p in model.named_parameters() if p.requires_grad}
        state_to_save = {k: v.cpu() for k, v in model.state_dict().items() if k in trainable_keys}
        is_adapter_only = True
    else:
        state_to_save = {k: v.cpu() for k, v in model.state_dict().items()}
        is_adapter_only = False

    payload = {
        "option": "B",
        "step": step,
        "best_val_loss": best_val_loss,
        "adapter_only": is_adapter_only,
        "model_config": dataclasses.asdict(model.config),
        "model_state_dict": state_to_save,
        "optimizer_state_dict": optimizer.state_dict(),
        "train_config": cfg,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"[Checkpoint] Saved Option B step {step} ({size_mb:.2f} MB) -> {path}")


@torch.no_grad()
def evaluate_option_b(
    model: LoopedTextDuplexModel,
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
        else contextlib.nullcontext()
    )
    for batch in val_loader:
        feats = batch["user_feats"].to(device, non_blocking=True)
        asst_text = batch["asst_text"].to(device, non_blocking=True)
        speaking = batch["asst_speaking_state"].to(device, non_blocking=True)
        with autocast_ctx:
            outputs = model(feats, asst_text, speaking)
            _, metrics = model.compute_loss(outputs, asst_text, loss_weights=loss_weights)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v
        count += 1
    model.train()
    return {k: v / max(1, count) for k, v in totals.items()}


def train_option_b(
    config_path: str,
    shard_dir_override: Optional[str] = None,
    checkpoint_dir_override: Optional[str] = None,
    max_steps_override: Optional[int] = None,
    device_override: Optional[str] = None,
    force_local_cache: bool = False,
) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg.get("seed", 42)))

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    loss_weights = dict(cfg["loss"])

    device_pref = device_override or str(train_cfg.get("device", "auto"))
    if device_pref == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_pref)
    use_bf16 = bool(train_cfg.get("bf16", True)) and device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[Train Option B] Device: {device} | BF16: {use_bf16}")

    raw_shard_dir = Path(shard_dir_override or data_cfg["feature_shard_dir"])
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

    train_ds = OptionBFeatureDataset(train_shards, seq_len=seq_len, window_stride=window_stride)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=int(train_cfg.get("num_workers", 2)) if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = None
    if val_shards:
        val_ds = OptionBFeatureDataset(val_shards, seq_len=seq_len, window_stride=seq_len)
        val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)

    # Sync encoder dim from shard metadata automatically
    cfg["encoder"]["d_enc"] = train_ds.meta["d_enc"]
    model = build_option_b_model(cfg).to(device)
    assert train_ds.meta["total_vocab_size"] == model.config.total_vocab_size

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Train Option B] Params: {total_params / 1e6:.2f}M total | "
        f"{trainable_params / 1e6:.3f}M trainable ({100.0 * trainable_params / total_params:.2f}%) | "
        f"freeze_backbone={model.config.freeze_backbone} | loops={model.config.num_loops}"
    )

    # Closed-form Ridge regression warm-start for AudioProjector (zero gradient steps!)
    if bool(model_cfg.get("ridge_init", True)):
        ridge_x, ridge_toks = train_ds.collect_ridge_pairs()
        if ridge_x is not None and ridge_toks is not None and len(ridge_x) >= 16:
            with torch.no_grad():
                target_embs = model.text_embedding.pretrained_emb(ridge_toks.to(device))
                ridge_stats = model.audio_projector.fit_ridge_closed_form(
                    ridge_x.to(device),
                    target_embs,
                    ridge_lambda=float(model_cfg.get("ridge_lambda", 10.0)),
                )
            print(
                f"[Ridge Warm-Start] Fitted closed-form projector on {int(ridge_stats['ridge_samples'])} frames: "
                f"MSE {ridge_stats['mse_before']:.4f} -> {ridge_stats['mse_after']:.4f}"
            )
        else:
            print("[Ridge Warm-Start] Skipped (fewer than 16 aligned speech-token frames).")

    base_lr = float(train_cfg.get("learning_rate", 1e-3))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    betas = tuple(train_cfg.get("betas", [0.9, 0.95]))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    grad_accum = int(train_cfg.get("grad_accum_steps", 4))
    warmup_steps = int(train_cfg.get("warmup_steps", 30))
    max_steps = int(train_cfg.get("max_steps", 400) if max_steps_override is None else max_steps_override)
    log_every = int(train_cfg.get("log_every_steps", 10))
    eval_every = int(train_cfg.get("eval_every_steps", 50))
    save_every_steps = int(train_cfg.get("save_every_steps", 100))
    save_every_sec = float(train_cfg.get("save_every_minutes", 15.0)) * 60.0

    ckpt_dir = Path(checkpoint_dir_override or train_cfg.get("checkpoint_dir", "artifacts/option_b_checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        betas=betas,
        weight_decay=weight_decay,
    )

    best_val_loss = float("inf")
    if max_steps == 0:
        save_option_b_checkpoint_atomic(ckpt_dir / "latest.pt", model, optimizer, 0, best_val_loss, cfg)
        return ckpt_dir / "latest.pt"

    model.train()
    data_iter = iter(train_loader)
    last_save_time = time.monotonic()
    t0 = time.monotonic()

    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )

    for step in range(1, max_steps + 1):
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

            feats = batch["user_feats"].to(device, non_blocking=True)
            asst_text = batch["asst_text"].to(device, non_blocking=True)
            speaking = batch["asst_speaking_state"].to(device, non_blocking=True)

            with autocast_ctx:
                outputs = model(feats, asst_text, speaking)
                loss, metrics = model.compute_loss(outputs, asst_text, loss_weights=loss_weights)
                scaled_loss = loss / float(grad_accum)

            assert torch.isfinite(scaled_loss), f"Non-finite loss at step {step}: {metrics}"
            scaled_loss.backward()

            for k, v in metrics.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], grad_clip
        ).item())
        optimizer.step()

        if step == 1 or step % log_every == 0 or step == max_steps:
            elapsed = time.monotonic() - t0
            print(
                f"step {step:4d}/{max_steps} | lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                f"tot {accum_metrics['loss_total']:.4f} | txt {accum_metrics['loss_text']:.4f} | "
                f"pad {accum_metrics['loss_pad']:.4f} | stop {accum_metrics['loss_stop']:.4f} | "
                f"stop_rec {accum_metrics['stop_recall']:.2f} | {elapsed:.1f}s"
            )

        if val_loader is not None and (step % eval_every == 0 or step == max_steps):
            val_m = evaluate_option_b(model, val_loader, device, use_bf16, loss_weights)
            print(
                f"  [VAL step {step}] tot {val_m['loss_total']:.4f} | txt {val_m['loss_text']:.4f} | "
                f"stop {val_m['loss_stop']:.4f} | stop_rec {val_m['stop_recall']:.2f}"
            )
            if val_m["loss_total"] < best_val_loss:
                best_val_loss = val_m["loss_total"]
                save_option_b_checkpoint_atomic(ckpt_dir / "best.pt", model, optimizer, step, best_val_loss, cfg)

        now = time.monotonic()
        if (step % save_every_steps == 0) or (step == max_steps) or ((now - last_save_time) >= save_every_sec):
            save_option_b_checkpoint_atomic(ckpt_dir / "latest.pt", model, optimizer, step, best_val_loss, cfg)
            last_save_time = now

    print(f"\nOption B training complete! Checkpoint: {ckpt_dir / 'latest.pt'}")
    return ckpt_dir / "latest.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Option B (Continuous Encoder + Frozen Looped LLM).")
    parser.add_argument("--config", type=str, default="configs/option_b_encoder_llm.yaml")
    parser.add_argument("--shard_dir", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force_local_cache", action="store_true")
    args = parser.parse_args()

    train_option_b(
        config_path=args.config,
        shard_dir_override=args.shard_dir,
        checkpoint_dir_override=args.checkpoint_dir,
        max_steps_override=args.max_steps,
        device_override=args.device,
        force_local_cache=args.force_local_cache,
    )


if __name__ == "__main__":
    main()
