"""Live Interactive Zero-Gradient Mid-Layer Ridge Voice Demo (Mac Microphone -> Frozen Whisper Encoder -> Frozen Qwen3.5-4B L=3).

ZERO Whisper text decoder is loaded or called.
Speech audio is encoded by frozen `openai/whisper-large-v3-turbo` encoder ONLY, multiplied by ONE
closed-form Ridge linear matrix (`W`, solved with zero gradients), and injected directly into
Layer 3 (the first Full-Attention layer) of frozen 4-bit `Qwen3.5-4B`.

Usage:
  Interactive Mac mic mode:
    python demo_ridge_live.py

  Quick 3-question brand-new smoke test (no mic needed):
    python demo_ridge_live.py --self-test

Interactive commands:
  <Enter>         Start recording -> speak -> press <Enter> to stop & send
  /qa             Switch to Spoken QA mode (default)
  /repeat         Switch to Verbatim Repeat mode (see what L=3 Ridge heard!)
  /both           Run BOTH Repeat + QA on every recording
  /1280           Use compact 1280-d L32 Ridge (best Spoken QA: 76.7%)
  /5120           Use 5120-d L24+L32_win3 Ridge (best Intent & Repeat)
  /tts            Toggle Kokoro TTS voice playback on/off
  /file <path>    Run inference on any .wav/.flac/.mp3 audio file
  /quit           Exit
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import queue
import sys
import time
from typing import Any, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch

from exp_l5_ridge_audio import pool_to_k_bins
from exp_ridge_encoder_scaling import build_mid_last_win3
from exp_ridge_scale_ablation import LLMBackend, get_test_k

SR = 16000


def trim_and_normalize_speech(
    wav: np.ndarray,
    sr: int = SR,
    pad_sec: float = 0.12,
    rel_thresh: float = 0.08,
    min_abs_rms: float = 0.008,
    target_rms: float = 0.08,
) -> np.ndarray:
    """Trim leading/trailing silence from live microphone audio and normalize RMS to match training audio."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) < int(0.2 * sr):
        return wav

    # Remove DC offset
    wav = wav - float(np.mean(wav))

    # Frame-wise RMS (20 ms windows, 10 ms hop)
    win = int(0.02 * sr)
    hop = int(0.01 * sr)
    n_frames = max(1, (len(wav) - win) // hop + 1)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        chunk = wav[s : s + win]
        rms[i] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))

    peak_rms = float(np.max(rms))
    thresh = max(min_abs_rms, peak_rms * rel_thresh)
    active = np.where(rms >= thresh)[0]
    if len(active) > 0:
        pad_samples = int(pad_sec * sr)
        start = max(0, int(active[0] * hop) - pad_samples)
        end = min(len(wav), int(active[-1] * hop + win) + pad_samples)
        wav = wav[start:end]

    # RMS normalize to ~-22 dBFS (matching LibriSpeech / Kokoro)
    cur_rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if cur_rms > 1e-4:
        gain = min(15.0, target_rms / cur_rms)
        wav = np.clip(wav * gain, -0.98, 0.98).astype(np.float32)
    return wav


def record_push_to_talk(sr: int = SR) -> np.ndarray:
    """Record mono 16 kHz audio from default Mac microphone until user presses Enter."""
    q: queue.Queue[np.ndarray] = queue.Queue()

    def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if status:
            print(f"  [Mic status] {status}", file=sys.stderr, flush=True)
        q.put(indata[:, 0].copy())

    chunks: List[np.ndarray] = []
    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=_cb):
        print("  [REC] Listening... speak now, then press <Enter> to stop.", flush=True)
        input()

    while not q.empty():
        chunks.append(q.get_nowait())
    if not chunks:
        return np.zeros(int(0.5 * sr), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


class LiveRidgeVoiceEngine:
    def __init__(
        self,
        ckpt_path: Path,
        whisper_id: str = "openai/whisper-large-v3-turbo",
        llm_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        enable_tts: bool = True,
    ) -> None:
        t0 = time.monotonic()
        print(f"[Init] Loading closed-form Ridge checkpoint: {ckpt_path}", flush=True)
        ckpt = np.load(ckpt_path)
        self.W_1280 = ckpt["W_q35_last"].astype(np.float32)
        self.xm_1280 = ckpt["xm_q35_last"].astype(np.float32)
        self.ym_1280 = ckpt["ym_q35_last"].astype(np.float32)
        self.ref_1280 = float(ckpt["ref_q35_last"][0])
        self.fpt_1280 = float(ckpt["ref_q35_last"][1])

        self.W_5120 = ckpt["W_q35_full"].astype(np.float32)
        self.xm_5120 = ckpt["xm_q35_full"].astype(np.float32)
        self.ym_5120 = ckpt["ym_q35_full"].astype(np.float32)
        self.dg_5120 = ckpt["dg_q35_full"].astype(np.float32)
        self.ref_5120 = float(ckpt["ref_q35_full"][0])
        self.fpt_5120 = float(ckpt["ref_q35_full"][1])

        print(f"[Init] Loading frozen {whisper_id} ENCODER ONLY (decoder deleted!)...", flush=True)
        from transformers import WhisperFeatureExtractor, WhisperModel

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "mps" else torch.float32
        self.fe = WhisperFeatureExtractor.from_pretrained(whisper_id)
        w_model = WhisperModel.from_pretrained(whisper_id)
        del w_model.decoder  # Guaranteed zero ASR text decoding!
        self.encoder = w_model.encoder.to(device=self.device, dtype=self.dtype).eval()
        del w_model

        print(f"[Init] Loading frozen {llm_id} (MLX 4-bit)...", flush=True)
        self.llm = LLMBackend(llm_id, "qwen35")

        self.tts = None
        if enable_tts:
            try:
                from data.generate_synthetic_bargein import TTSBackend

                self.tts = TTSBackend(engine="kokoro", kokoro_voice="af_heart")
            except Exception as e:
                print(f"[Warn] Kokoro TTS unavailable ({e}); text-only replies enabled.", flush=True)

        # Warm up Whisper MPS + MLX kernels once so first live turn is snappy
        dummy = np.zeros(SR, dtype=np.float32)
        self._encode_audio(dummy)
        print(f"[Ready] Live Zero-Gradient L=3 Ridge Engine loaded in {time.monotonic() - t0:.1f}s!\n", flush=True)

    def _encode_audio(self, wav_16k: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        t0 = time.monotonic()
        nf = max(4, min(1500, int(math.ceil(len(wav_16k) / 320.0))))
        mel = self.fe([wav_16k], sampling_rate=SR, return_tensors="pt").input_features.to(
            device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            out = self.encoder(mel, output_hidden_states=True)
            if self.device == "mps":
                torch.mps.synchronize()
            hm = out.hidden_states[24][0, :nf, :].cpu().numpy().astype(np.float32)
            hl = out.last_hidden_state[0, :nf, :].cpu().numpy().astype(np.float32)
        enc_ms = (time.monotonic() - t0) * 1000.0
        return hm, hl, enc_ms

    def infer_audio(
        self,
        raw_wav: np.ndarray,
        mode: str = "qa",
        feat_dim: int = 1280,
        trim: bool = True,
    ) -> dict:
        wav = trim_and_normalize_speech(raw_wav) if trim else raw_wav.astype(np.float32)
        dur_sec = len(wav) / float(SR)

        hm, hl, enc_ms = self._encode_audio(wav)

        t_ridge = time.monotonic()
        if feat_dim == 1280:
            k_t = get_test_k(hl.shape[0], "token_aligned", self.fpt_1280)
            X_t = pool_to_k_bins(hl, k_t)
            Y_hat = (X_t - self.xm_1280) @ self.W_1280 + self.ym_1280
            Y_hat = (Y_hat * (self.ref_1280 / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)
        else:
            k_t = get_test_k(hl.shape[0], "token_aligned", self.fpt_5120)
            X_t = build_mid_last_win3(hm, hl, k_t)
            Y_hat = ((X_t - self.xm_5120) @ self.W_5120) * self.dg_5120 + self.ym_5120
            Y_hat = (Y_hat * (self.ref_5120 / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)
        ridge_ms = (time.monotonic() - t_ridge) * 1000.0

        out: dict = {
            "dur_sec": round(dur_sec, 2),
            "k_slots": k_t,
            "enc_ms": round(enc_ms, 1),
            "ridge_ms": round(ridge_ms, 2),
        }

        if mode in ("repeat", "both"):
            t_g = time.monotonic()
            rep = self.llm.generate_with_patch(self.llm.rep_prefix, self.llm.rep_suffix, 3, Y_hat, max_new_tokens=40)
            out["repeat"] = rep
            out["repeat_ms"] = round((time.monotonic() - t_g) * 1000.0, 1)

        if mode in ("qa", "both"):
            t_g = time.monotonic()
            ans = self.llm.generate_with_patch(self.llm.qa_prefix, self.llm.qa_suffix, 3, Y_hat, max_new_tokens=48)
            out["qa"] = ans
            out["qa_ms"] = round((time.monotonic() - t_g) * 1000.0, 1)

        mx.clear_cache()
        return out

    def speak(self, text: str) -> None:
        if self.tts is None or not text.strip():
            return
        wav_24k, _ = self.tts.synthesize(text, role="assistant")
        sd.play(wav_24k, samplerate=24000)
        sd.wait()


def run_self_test(engine: LiveRidgeVoiceEngine) -> None:
    """Test 5 brand-new unseen questions (NOT in fit or HELD_OUT_QA!) through the exact live pipeline."""
    from data.generate_synthetic_bargein import TTSBackend

    tts = engine.tts or TTSBackend(engine="kokoro", kokoro_voice="af_heart")
    brand_new_prompts = [
        "What is the capital of Canada?",
        "How many continents are there on Earth?",
        "What is five times nine?",
        "Which planet is closest to the Sun?",
        "Who was the first president of the United States?",
    ]
    print("=== Brand-New Unseen Live Pipeline Self-Test (5 Fresh Questions + Leading/Trailing Silence!) ===")
    for idx, q in enumerate(brand_new_prompts):
        wav_24k, _ = tts.synthesize(q, role="user" if idx % 2 else "assistant")
        n16 = int(round(len(wav_24k) * (16000.0 / 24000.0)))
        w16 = np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(wav_24k)), wav_24k).astype(np.float32)
        # Simulate real push-to-talk: add 0.5s leading + 0.5s trailing quiet room noise!
        rng = np.random.default_rng(idx)
        lead = (rng.standard_normal(int(0.5 * SR)) * 0.002).astype(np.float32)
        trail = (rng.standard_normal(int(0.5 * SR)) * 0.002).astype(np.float32)
        raw_mic = np.concatenate([lead, w16, trail])

        res = engine.infer_audio(raw_mic, mode="both", feat_dim=1280, trim=True)
        tot_ms = res["enc_ms"] + res["ridge_ms"] + res["qa_ms"]
        print(f"\n  Spoken (ground truth): {q}")
        print(f"  L=3 Ridge Heard (/repeat): {res['repeat']}")
        print(f"  L=3 Ridge Answer (/qa):    {res['qa']}")
        print(
            f"  [Latency] Active={res['dur_sec']}s (K={res['k_slots']}) | "
            f"WhisperEnc={res['enc_ms']}ms | Ridge={res['ridge_ms']}ms | "
            f"Qwen3.5={res['qa_ms']}ms | Total={tot_ms:.1f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="artifacts/ridge_scale_turbo_14k/ridge_N10500.npz")
    parser.add_argument("--mode", type=str, default="both", choices=("qa", "repeat", "both"))
    parser.add_argument("--feat", type=int, default=1280, choices=(1280, 5120))
    parser.add_argument("--no-tts", action="store_true", help="Disable spoken Kokoro TTS replies")
    parser.add_argument("--self-test", action="store_true", help="Run 5 brand-new unseen spoken questions")
    args = parser.parse_args()

    engine = LiveRidgeVoiceEngine(Path(args.ckpt), enable_tts=(not args.no_tts))

    if args.self_test:
        run_self_test(engine)
        return

    mode = args.mode
    feat_dim = args.feat
    speak_on = not args.no_tts
    print("Commands: <Enter> record | /qa /repeat /both | /1280 /5120 | /tts | /file <wav> | /quit")
    print(f"Active config: mode={mode} | feat={feat_dim}-d | tts={'ON' if speak_on else 'OFF'}\n")

    while True:
        try:
            cmd = input(f"[mode={mode} {feat_dim}d] Press <Enter> to speak (or /cmd): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if cmd == "/quit":
            break
        if cmd in ("/qa", "/repeat", "/both"):
            mode = cmd[1:]
            print(f"  -> Mode switched to: {mode}")
            continue
        if cmd in ("/1280", "/5120"):
            feat_dim = int(cmd[1:])
            print(f"  -> Ridge feature dim switched to: {feat_dim}-d")
            continue
        if cmd == "/tts":
            speak_on = not speak_on
            print(f"  -> Spoken TTS reply: {'ON' if speak_on else 'OFF'}")
            continue
        if cmd.startswith("/file "):
            fpath = Path(cmd[6:].strip()).expanduser()
            if not fpath.exists():
                print(f"  [Error] File not found: {fpath}")
                continue
            w, sr = sf.read(fpath, dtype="float32")
            if w.ndim > 1:
                w = w[:, 0]
            if sr != SR:
                n16 = int(round(len(w) * (SR / float(sr))))
                w = np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(w)), w).astype(np.float32)
            raw_wav = w
        elif cmd == "":
            raw_wav = record_push_to_talk(SR)
        else:
            print("  Unknown command. Press <Enter> to speak or use /qa /repeat /both /1280 /5120 /tts /file /quit.")
            continue

        res = engine.infer_audio(raw_wav, mode=mode, feat_dim=feat_dim, trim=True)
        print(
            f"  [Timing] Active={res['dur_sec']}s (K={res['k_slots']}) | "
            f"WhisperEnc={res['enc_ms']}ms | Ridge={res['ridge_ms']}ms"
        )
        if "repeat" in res:
            print(f"  [L=3 Heard ] ({res['repeat_ms']}ms): {res['repeat']}")
        if "qa" in res:
            tot = res["enc_ms"] + res["ridge_ms"] + res["qa_ms"]
            print(f"  [L=3 Answer] ({res['qa_ms']}ms | E2E {tot:.0f}ms): {res['qa']}")
            if speak_on:
                engine.speak(res["qa"])
        print()


if __name__ == "__main__":
    main()
