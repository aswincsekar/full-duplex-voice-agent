"""Option B Autoregressive Evaluation with Decoupled Streaming TTS & Instant <STOP> Cutoff.

Runs 12.5 Hz frame-by-frame inference over a held-out stereo barge-in clip:
  1. Feeds continuous user speech encoder features at frame t into the frozen Looped LLM.
  2. Buffers emitted text tokens into short speech chunks synthesized by a decoupled TTS
     engine (kokoro / edge-tts / synthetic fallback).
  3. Immediately mutes/fades out playing TTS audio on the exact frame <STOP> is emitted!
  4. Reports:
       - Timestamped emitted text + <STOP> control stream
       - Exact <STOP> detection latency and <= 320 ms assistant silence-drop PASS/FAIL
       - Combined 24 kHz stereo WAV (Ch 0 = User, Ch 1 = Streaming-TTS Assistant)
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
from transformers import AutoTokenizer

from data.extract_encoder_features import FRAME_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME, FrozenSpeechEncoder
from data.generate_synthetic_bargein import TTSBackend, _apply_fade_out
from eval_bargein import analyze_bargein_silence_drop
from model.duplex_text_core import DuplexTextCoreConfig, LoopedTextDuplexModel


class StreamingTTSScheduler:
    """Simulates real-time streaming TTS playback with instant <STOP> interruption & fade-out."""

    def __init__(self, total_frames: int, tts: TTSBackend) -> None:
        self.total_frames = total_frames
        self.total_samples = total_frames * SAMPLES_PER_FRAME
        self.tts = tts
        self.timeline = np.zeros(self.total_samples, dtype=np.float32)
        self.active_end_sample: int = 0
        self.pending_tokens: List[str] = []
        self.pending_start_frame: Optional[int] = None
        self.idle_frames: int = 0
        self.interrupt_frames: List[int] = []

    def is_speaking(self, frame_idx: int) -> int:
        """Return 1 if assistant TTS audio is currently playing at `frame_idx`, else 0."""
        cur_sample = frame_idx * SAMPLES_PER_FRAME
        return 1 if cur_sample < self.active_end_sample else 0

    def push_text_piece(self, piece: str, frame_idx: int) -> None:
        if self.pending_start_frame is None:
            self.pending_start_frame = frame_idx
        self.pending_tokens.append(piece)
        self.idle_frames = 0

        # Flush chunk at sentence/clause boundaries or once ~6 tokens accumulate
        joined = "".join(self.pending_tokens)
        if any(p in piece for p in (".", "!", "?", ",")) or len(self.pending_tokens) >= 6:
            self.flush(frame_idx)

    def step_pad(self, frame_idx: int) -> None:
        if self.pending_tokens:
            self.idle_frames += 1
            if self.idle_frames >= 3:
                self.flush(frame_idx)

    def flush(self, frame_idx: int) -> None:
        text = "".join(self.pending_tokens).strip()
        self.pending_tokens.clear()
        start_f = self.pending_start_frame if self.pending_start_frame is not None else frame_idx
        self.pending_start_frame = None
        self.idle_frames = 0
        if not text:
            return

        wav, _ = self.tts.synthesize(text, role="assistant")
        start_sample = max(start_f * SAMPLES_PER_FRAME, self.active_end_sample)
        if start_sample >= self.total_samples:
            return
        end_sample = min(self.total_samples, start_sample + len(wav))
        self.timeline[start_sample:end_sample] += wav[: end_sample - start_sample]
        self.active_end_sample = max(self.active_end_sample, end_sample)

    def interrupt_at(self, frame_idx: int) -> None:
        """Immediately truncate & fade out playing TTS audio on <STOP>."""
        self.interrupt_frames.append(frame_idx)
        self.pending_tokens.clear()
        self.pending_start_frame = None
        self.idle_frames = 0

        cut_sample = min(self.total_samples, frame_idx * SAMPLES_PER_FRAME)
        if self.active_end_sample > cut_sample:
            fade_len = min(int(0.025 * SAMPLE_RATE), cut_sample)  # 25 ms click-free fade
            if fade_len > 0:
                self.timeline[cut_sample - fade_len : cut_sample] = _apply_fade_out(
                    self.timeline[cut_sample - fade_len : cut_sample], fade_samples=fade_len
                )
            self.timeline[cut_sample : self.active_end_sample] = 0.0
            self.active_end_sample = cut_sample

    def finalize(self) -> np.ndarray:
        self.flush(self.total_frames - 1)
        return np.clip(self.timeline, -1.0, 1.0)


def load_option_b_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> Tuple[LoopedTextDuplexModel, Dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    core_cfg = DuplexTextCoreConfig(**ckpt["model_config"])

    if core_cfg.warm_start_backbone:
        model = LoopedTextDuplexModel.from_pretrained_backbone(core_cfg)
    else:
        model = LoopedTextDuplexModel.from_dummy_config(core_cfg)

    strict = not bool(ckpt.get("adapter_only", False))
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    if not strict:
        assert not unexpected, f"Unexpected keys in Option B checkpoint: {unexpected}"
    model.to(device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def run_option_b_eval(
    config_path: str,
    checkpoint_path: str,
    wav_path: Optional[str] = None,
    val_shard_path: Optional[str] = None,
    clip_index: int = 0,
    barge_in_sec_override: Optional[float] = None,
    tts_engine_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    device_str: str = "auto",
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    enc_cfg = cfg["encoder"]
    eval_cfg = cfg["eval"]
    data_cfg = cfg["data"]

    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    print(f"[Eval Option B] Loading checkpoint {checkpoint_path} on {device}...")
    model, _ = load_option_b_checkpoint(checkpoint_path, device=device)
    tokenizer = AutoTokenizer.from_pretrained(model.config.backbone_name)

    barge_in_sec: Optional[float] = barge_in_sec_override
    clip_id = "option_b_eval"
    user_wav_24k: Optional[np.ndarray] = None

    if wav_path is not None:
        wav_file = Path(wav_path)
        clip_id = wav_file.stem
        stereo, sr = sf.read(str(wav_file), dtype="float32")
        assert stereo.ndim == 2 and stereo.shape[1] == 2
        if sr != SAMPLE_RATE:
            stereo = torchaudio.functional.resample(torch.from_numpy(stereo.T), sr, SAMPLE_RATE).T.numpy()
        user_wav_24k = stereo[:, 0]
        encoder = FrozenSpeechEncoder(
            encoder_type=str(enc_cfg.get("type", "whisper")),
            model_id=str(enc_cfg.get("model_id", "openai/whisper-base.en")),
            device=device,
        )
        user_feats = encoder.extract(user_wav_24k)
    else:
        shard_file = Path(val_shard_path or (Path(data_cfg["feature_shard_dir"]) / "val_shard_000.pt"))
        payload = torch.load(shard_file, map_location="cpu", weights_only=False)
        clip = payload["clips"][clip_index]
        clip_id = clip["clip_id"]
        user_feats = clip["user_feats"].to(torch.float32)
        if barge_in_sec is None and clip.get("barge_in_times_sec"):
            barge_in_sec = float(clip["barge_in_times_sec"][0])
        if clip.get("wav_path") and Path(clip["wav_path"]).exists():
            stereo, sr = sf.read(clip["wav_path"], dtype="float32")
            if sr != SAMPLE_RATE:
                stereo = torchaudio.functional.resample(torch.from_numpy(stereo.T), sr, SAMPLE_RATE).T.numpy()
            user_wav_24k = stereo[:, 0]

    max_frames = eval_cfg.get("max_frames", None)
    T = int(user_feats.shape[0])
    if max_frames is not None:
        T = min(T, int(max_frames))

    user_feats_btd = user_feats[:T].unsqueeze(0).to(device=device, dtype=torch.float32)

    tts = TTSBackend(engine=tts_engine_override or str(eval_cfg.get("tts_engine", "auto")))
    scheduler = StreamingTTSScheduler(total_frames=T, tts=tts)

    asst_text_prev = torch.full((1, 1), model.config.text_bos_id, device=device, dtype=torch.long)
    kv_caches = model.temporal_core.init_kv_caches()

    events: List[Dict[str, Any]] = []
    emitted_word_ids: List[int] = []
    stop_times_sec: List[float] = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )

    print(f"[Eval Option B] Running 12.5 Hz autoregressive inference on {clip_id} ({T} frames = {T / FRAME_RATE:.2f}s)...")
    with autocast_ctx:
        for t in range(T):
            speaking_bit = scheduler.is_speaking(t)
            speaking_t = torch.tensor([[speaking_bit]], device=device, dtype=torch.long)

            next_tok, kv_caches, _ = model.step(
                user_audio_feat_t=user_feats_btd[:, t : t + 1, :],
                asst_text_prev=asst_text_prev,
                asst_speaking_state_t=speaking_t,
                past_key_values=kv_caches,
                position_offset=t,
                temperature=float(eval_cfg.get("temperature", 0.0)),
            )
            tid = int(next_tok.item())
            asst_text_prev = next_tok

            if tid == model.config.text_stop_id:
                scheduler.interrupt_at(t)
                stop_t = round(t / FRAME_RATE, 2)
                stop_times_sec.append(stop_t)
                events.append({"frame": t, "time_sec": stop_t, "type": "STOP", "text": "<STOP>"})
            elif tid == model.config.text_pad_id or tid == model.config.text_bos_id:
                scheduler.step_pad(t)
            else:
                piece = tokenizer.decode([tid], skip_special_tokens=False)
                scheduler.push_text_piece(piece, t)
                emitted_word_ids.append(tid)
                events.append({"frame": t, "time_sec": round(t / FRAME_RATE, 2), "type": "TEXT", "text": piece})

    pred_asst_wav = scheduler.finalize()
    transcript = tokenizer.decode(emitted_word_ids, skip_special_tokens=True).strip()

    print("\n=== Option B Full-Duplex Text + <STOP> Stream ===")
    print(f"Transcript: {transcript or '<empty>'}")
    print(f"<STOP> triggers (sec): {stop_times_sec}")
    for ev in events[:50]:
        print(f"  [t={ev['time_sec']:6.2f}s | f={ev['frame']:4d}] {ev['type']:4s} {ev['text']!r}")

    bargein_report = None
    if barge_in_sec is not None:
        bargein_report = analyze_bargein_silence_drop(
            asst_wav=pred_asst_wav,
            barge_in_time_sec=barge_in_sec,
            silence_window_ms=int(eval_cfg.get("silence_window_ms", 320)),
            silence_dbfs_threshold=float(eval_cfg.get("silence_dbfs_threshold", -32.0)),
            silence_drop_db_threshold=float(eval_cfg.get("silence_drop_db_threshold", 15.0)),
        )
        # Also record exact <STOP> token latency relative to barge_in_sec
        post_stops = [round((st - barge_in_sec) * 1000.0, 1) for st in stop_times_sec if st >= barge_in_sec]
        bargein_report["stop_token_latencies_ms"] = post_stops
        status = "PASS" if bargein_report["dropped_to_silence_within_window"] else "FAIL"
        print(
            f"\n=== Option B Barge-In Check: {status} ===\n"
            f"  barge_in={barge_in_sec:.2f}s | <STOP> latencies={post_stops} ms | "
            f"audio stop={bargein_report['detected_stop_latency_ms']} ms"
        )

    out_dir = Path(output_dir_override or eval_cfg.get("output_dir", "artifacts/option_b_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if user_wav_24k is None:
        user_wav_24k = np.zeros_like(pred_asst_wav)

    out_len = min(len(user_wav_24k), len(pred_asst_wav))
    stereo_out = np.stack([user_wav_24k[:out_len], pred_asst_wav[:out_len]], axis=1)
    out_wav_path = out_dir / f"{clip_id}_option_b_stereo.wav"
    sf.write(str(out_wav_path), stereo_out, SAMPLE_RATE, subtype="PCM_16")

    report = {
        "option": "B",
        "clip_id": clip_id,
        "checkpoint": str(checkpoint_path),
        "num_frames": T,
        "output_stereo_wav": str(out_wav_path.resolve()),
        "transcript": transcript,
        "stop_times_sec": stop_times_sec,
        "events": events,
        "barge_in_analysis": bargein_report,
    }
    report_path = out_dir / f"{clip_id}_option_b_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved combined stereo WAV -> {out_wav_path}")
    print(f"Saved evaluation report   -> {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Option B full-duplex text core + streaming TTS.")
    parser.add_argument("--config", type=str, default="configs/option_b_encoder_llm.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--wav", type=str, default=None)
    parser.add_argument("--val_shard", type=str, default=None)
    parser.add_argument("--clip_index", type=int, default=0)
    parser.add_argument("--barge_in_sec", type=float, default=None)
    parser.add_argument("--tts", type=str, default=None, choices=["auto", "kokoro", "macos_say", "edge-tts", "synthetic"])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_option_b_eval(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        wav_path=args.wav,
        val_shard_path=args.val_shard,
        clip_index=args.clip_index,
        barge_in_sec_override=args.barge_in_sec,
        tts_engine_override=args.tts,
        output_dir_override=args.output_dir,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
