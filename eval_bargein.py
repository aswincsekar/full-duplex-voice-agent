"""Autoregressive frame-by-frame barge-in evaluation script.

Runs causal 12.5 Hz inference on a held-out stereo test clip with a scripted user
barge-in, decodes the predicted 4-codebook assistant stream back to 24 kHz audio
via frozen kyutai/mimi, and logs:
  1. Decoded inner-monologue assistant text stream with frame timestamps
  2. Whether assistant audio energy drops to silence within 320 ms (4 frames) of user barge-in
  3. Saves a combined stereo .wav (Ch 0 = user, Ch 1 = predicted assistant) + JSON report
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
from transformers import AutoTokenizer

from data.tokenize_mimi import encode_channel_mimi, load_frozen_mimi
from model.looped_duplex import LoopedDuplexConfig, LoopedDuplexModel

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
SAMPLES_PER_FRAME = int(SAMPLE_RATE / FRAME_RATE)  # 1920


def compute_frame_rms_dbfs(mono_wav: np.ndarray, samples_per_frame: int = SAMPLES_PER_FRAME) -> np.ndarray:
    """Compute per-80ms-frame RMS energy in dBFS."""
    n_frames = len(mono_wav) // samples_per_frame
    if n_frames == 0:
        return np.array([-100.0], dtype=np.float32)
    trimmed = mono_wav[: n_frames * samples_per_frame].reshape(n_frames, samples_per_frame)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-6))
    return dbfs.astype(np.float32)


def analyze_bargein_silence_drop(
    asst_wav: np.ndarray,
    barge_in_time_sec: float,
    silence_window_ms: int = 320,
    silence_dbfs_threshold: float = -32.0,
    silence_drop_db_threshold: float = 15.0,
) -> Dict[str, Any]:
    """Check whether assistant audio RMS drops to silence within `silence_window_ms` of barge-in."""
    frame_db = compute_frame_rms_dbfs(asst_wav, SAMPLES_PER_FRAME)
    barge_frame = int(round(barge_in_time_sec * FRAME_RATE))
    window_frames = max(1, int(math.ceil((silence_window_ms / 1000.0) * FRAME_RATE)))

    pre_start = max(0, barge_frame - 6)
    pre_end = max(pre_start + 1, min(len(frame_db), barge_frame))
    pre_db = float(np.median(frame_db[pre_start:pre_end])) if pre_end > pre_start else -100.0

    # Check frames from barge_frame + 1 through barge_frame + window_frames (inclusive)
    # (frame +4 corresponds to 320 ms after barge-in onset)
    post_start = min(len(frame_db) - 1, barge_frame + 1)
    post_end = min(len(frame_db), barge_frame + window_frames + 1)
    post_slice = frame_db[post_start:post_end]

    drop_frame_offset: Optional[int] = None
    min_post_db = float(np.min(post_slice)) if len(post_slice) > 0 else -100.0
    for idx, val_db in enumerate(post_slice, start=1):
        is_below_abs = val_db <= silence_dbfs_threshold
        is_large_drop = (pre_db - val_db) >= silence_drop_db_threshold
        if is_below_abs or is_large_drop:
            drop_frame_offset = idx
            break

    passed = drop_frame_offset is not None
    stop_latency_ms = int(drop_frame_offset * 80) if drop_frame_offset is not None else None

    trace_start = max(0, barge_frame - 4)
    trace_end = min(len(frame_db), barge_frame + window_frames + 5)
    energy_trace = [
        {
            "frame": int(f),
            "rel_ms": int((f - barge_frame) * 80),
            "asst_dbfs": round(float(frame_db[f]), 2),
        }
        for f in range(trace_start, trace_end)
    ]

    return {
        "barge_in_time_sec": round(barge_in_time_sec, 4),
        "barge_in_frame": barge_frame,
        "silence_window_ms": silence_window_ms,
        "pre_bargein_median_dbfs": round(pre_db, 2),
        "min_dbfs_within_window": round(min_post_db, 2),
        "dropped_to_silence_within_window": passed,
        "detected_stop_latency_ms": stop_latency_ms,
        "energy_trace": energy_trace,
    }


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[LoopedDuplexModel, Dict[str, Any]]:
    """Reconstruct LoopedDuplexModel cleanly from saved checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg_dict = ckpt["model_config"]
    duplex_cfg = LoopedDuplexConfig(**model_cfg_dict)

    if duplex_cfg.warm_start_backbone:
        model = LoopedDuplexModel.from_pretrained_backbone(duplex_cfg)
    else:
        model = LoopedDuplexModel.from_dummy_config(duplex_cfg)

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def decode_mimi_codes(
    mimi: Any,
    asst_codes: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Decode [1, T, 4] assistant codes back to 24 kHz mono float32 audio via frozen kyutai/mimi."""
    assert asst_codes.ndim == 3 and asst_codes.shape[0] == 1 and asst_codes.shape[2] == 4
    codes_bqt = asst_codes.transpose(1, 2).contiguous().to(device=device, dtype=torch.long)  # [1, 4, T]
    dec_out = mimi.decode(codes_bqt)
    audio = dec_out.audio_values if hasattr(dec_out, "audio_values") else dec_out[0]
    wav = audio.squeeze().detach().cpu().float().numpy()
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


@torch.no_grad()
def run_bargein_eval(
    config_path: str,
    checkpoint_path: str,
    wav_path: Optional[str] = None,
    val_shard_path: Optional[str] = None,
    clip_index: int = 0,
    barge_in_sec_override: Optional[float] = None,
    output_dir_override: Optional[str] = None,
    device_str: str = "auto",
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    audio_cfg = cfg["audio"]
    eval_cfg = cfg["eval"]
    data_cfg = cfg["data"]

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    print(f"[Eval] Loading checkpoint {checkpoint_path} on {device}...")
    model, _ = load_model_from_checkpoint(checkpoint_path, device=device)

    mimi_model_id = str(audio_cfg.get("mimi_model_id", "kyutai/mimi"))
    num_codebooks = int(audio_cfg.get("num_codebooks", 4))
    print(f"[Eval] Loading frozen Mimi codec ({mimi_model_id})...")
    mimi = load_frozen_mimi(mimi_model_id, device=device)

    tokenizer = AutoTokenizer.from_pretrained(model.config.backbone_name)

    # Resolve held-out stereo test clip & user Mimi tokens
    barge_in_sec: Optional[float] = barge_in_sec_override
    clip_id = "eval_clip"
    user_wav_24k: Optional[np.ndarray] = None

    if wav_path is not None:
        wav_file = Path(wav_path)
        clip_id = wav_file.stem
        stereo, sr = sf.read(str(wav_file), dtype="float32")
        assert stereo.ndim == 2 and stereo.shape[1] == 2, f"Expected stereo WAV, got {stereo.shape}"
        if sr != SAMPLE_RATE:
            stereo = torchaudio.functional.resample(torch.from_numpy(stereo.T), sr, SAMPLE_RATE).T.numpy()
        user_wav_24k = stereo[:, 0]
        user_codes = encode_channel_mimi(mimi, user_wav_24k, num_codebooks=num_codebooks, device=device)
    else:
        shard_file = Path(val_shard_path or (Path(data_cfg["shard_dir"]) / "val_shard_000.pt"))
        payload = torch.load(shard_file, map_location="cpu", weights_only=False)
        clip = payload["clips"][clip_index]
        clip_id = clip["clip_id"]
        user_codes = clip["user_codes"].to(torch.long)
        if barge_in_sec is None and clip.get("barge_in_times_sec"):
            barge_in_sec = float(clip["barge_in_times_sec"][0])
        if clip.get("wav_path") and Path(clip["wav_path"]).exists():
            stereo, sr = sf.read(clip["wav_path"], dtype="float32")
            if sr != SAMPLE_RATE:
                stereo = torchaudio.functional.resample(torch.from_numpy(stereo.T), sr, SAMPLE_RATE).T.numpy()
            user_wav_24k = stereo[:, 0]

    max_frames = eval_cfg.get("max_frames", None)
    T = int(user_codes.shape[0])
    if max_frames is not None:
        T = min(T, int(max_frames))
    user_codes_btq = user_codes[:T].unsqueeze(0).to(device=device, dtype=torch.long)  # [1, T, 4]

    # Autoregressive frame-by-frame decoding at 12.5 Hz
    asst_audio_prev = torch.full(
        (1, 1, num_codebooks), model.config.audio_bos_id, device=device, dtype=torch.long
    )
    asst_text_prev = torch.full(
        (1, 1), model.config.text_bos_id, device=device, dtype=torch.long
    )
    kv_caches = model.temporal_core.init_kv_caches()

    pred_audio_frames: List[torch.Tensor] = []
    pred_text_frames: List[int] = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    print(f"[Eval] Running frame-by-frame autoregressive inference on {clip_id} ({T} frames = {T / FRAME_RATE:.2f}s)...")
    with autocast_ctx:
        for t in range(T):
            next_audio, next_text, kv_caches, _ = model.step(
                user_audio_t=user_codes_btq[:, t : t + 1, :],
                asst_audio_prev=asst_audio_prev,
                asst_text_prev=asst_text_prev,
                past_key_values=kv_caches,
                position_offset=t,
                text_temperature=float(eval_cfg.get("text_temperature", 0.0)),
                cb0_temperature=float(eval_cfg.get("cb0_temperature", 0.6)),
                cb0_top_k=int(eval_cfg.get("cb0_top_k", 50)),
                acoustic_temperature=float(eval_cfg.get("acoustic_temperature", 0.6)),
                acoustic_top_k=int(eval_cfg.get("acoustic_top_k", 50)),
            )
            pred_audio_frames.append(next_audio)
            pred_text_frames.append(int(next_text.item()))
            asst_audio_prev = next_audio
            asst_text_prev = next_text

    pred_asst_codes = torch.cat(pred_audio_frames, dim=1)  # [1, T, 4]
    pred_asst_wav = decode_mimi_codes(mimi, pred_asst_codes, device=device)

    # 1. Decode inner-monologue text output
    monologue_events = []
    emitted_ids = []
    for f_idx, tid in enumerate(pred_text_frames):
        if tid != model.config.text_pad_id and tid != model.config.text_bos_id:
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            monologue_events.append(
                {"frame": f_idx, "time_sec": round(f_idx / FRAME_RATE, 2), "token_id": tid, "text": piece}
            )
            emitted_ids.append(tid)
    monologue_transcript = tokenizer.decode(emitted_ids, skip_special_tokens=True).strip()

    print("\n=== Inner-Monologue Text Output ===")
    print(f"Transcript: {monologue_transcript or '<empty>'}")
    for ev in monologue_events[:40]:
        print(f"  [t={ev['time_sec']:6.2f}s | f={ev['frame']:4d}] {ev['text']!r}")
    if len(monologue_events) > 40:
        print(f"  ... ({len(monologue_events) - 40} more tokens)")

    # 2. Check barge-in silence drop within 320 ms
    bargein_report = None
    if barge_in_sec is not None:
        bargein_report = analyze_bargein_silence_drop(
            asst_wav=pred_asst_wav,
            barge_in_time_sec=barge_in_sec,
            silence_window_ms=int(eval_cfg.get("silence_window_ms", 320)),
            silence_dbfs_threshold=float(eval_cfg.get("silence_dbfs_threshold", -32.0)),
            silence_drop_db_threshold=float(eval_cfg.get("silence_drop_db_threshold", 15.0)),
        )
        status = "PASS" if bargein_report["dropped_to_silence_within_window"] else "FAIL"
        print("\n=== Barge-In Interruption Latency Check ===")
        print(
            f"Status: {status} | barge_in={bargein_report['barge_in_time_sec']:.2f}s | "
            f"pre_rms={bargein_report['pre_bargein_median_dbfs']:.1f} dBFS | "
            f"min_within_{bargein_report['silence_window_ms']}ms={bargein_report['min_dbfs_within_window']:.1f} dBFS | "
            f"detected_stop={bargein_report['detected_stop_latency_ms']} ms"
        )
        for row in bargein_report["energy_trace"]:
            marker = " <-- BARGE-IN" if row["rel_ms"] == 0 else ""
            print(f"  rel={row['rel_ms']:+4d} ms (f={row['frame']:4d}): {row['asst_dbfs']:6.2f} dBFS{marker}")

    # 3. Save combined stereo .wav (Ch 0 = User, Ch 1 = Predicted Assistant)
    out_dir = Path(output_dir_override or eval_cfg.get("output_dir", "artifacts/eval_outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if user_wav_24k is None:
        # Decode user Mimi codes as fallback if original WAV path isn't present
        user_wav_24k = decode_mimi_codes(mimi, user_codes_btq, device=device)

    out_len = min(len(user_wav_24k), len(pred_asst_wav))
    stereo_out = np.stack([user_wav_24k[:out_len], pred_asst_wav[:out_len]], axis=1)
    out_wav_path = out_dir / f"{clip_id}_eval_stereo.wav"
    sf.write(str(out_wav_path), stereo_out, SAMPLE_RATE, subtype="PCM_16")

    report = {
        "clip_id": clip_id,
        "checkpoint": str(checkpoint_path),
        "num_frames": T,
        "output_stereo_wav": str(out_wav_path.resolve()),
        "inner_monologue_transcript": monologue_transcript,
        "inner_monologue_events": monologue_events,
        "barge_in_analysis": bargein_report,
    }
    report_path = out_dir / f"{clip_id}_eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved combined stereo WAV -> {out_wav_path}")
    print(f"Saved evaluation report   -> {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate autoregressive barge-in on held-out stereo clip.")
    parser.add_argument("--config", type=str, default="configs/poc_150m.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--wav", type=str, default=None, help="Optional stereo WAV file to evaluate.")
    parser.add_argument("--val_shard", type=str, default=None, help="Optional val_shard_*.pt file.")
    parser.add_argument("--clip_index", type=int, default=0)
    parser.add_argument("--barge_in_sec", type=float, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_bargein_eval(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        wav_path=args.wav,
        val_shard_path=args.val_shard,
        clip_index=args.clip_index,
        barge_in_sec_override=args.barge_in_sec,
        output_dir_override=args.output_dir,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
