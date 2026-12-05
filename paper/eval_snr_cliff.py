"""Controlled Benchmark 1: Sim-to-Real Barge-In SNR Cliff (-3 dB to +15 dB).

Evaluates 4 full-duplex barge-in controllers on the EXACT SAME unseen LibriSpeech human speakers
(6 held-out speakers never seen during Path B training) mixed over realistic 150 ms MacBook room echo:
  1. Path B L4 Dual-Stream Projector (LoRA scale=0.0, frozen base Qwen3-4B)
  2. Path B L4 + Text LoRA Attached (LoRA scale=1.0 — quantifies mid-layer adapter interference!)
  3. Software PBFDAF AEC + 84 ms MPS `whisper-small.en` Semantic Gate
  4. Hardware VPIO-Grade AEC (-35 dB echo attenuation, matching measured MacBook VPIO) + Semantic Gate

Measures:
  - Barge-in recall across SNR in {-3, 0, +3, +6, +9, +12, +15} dB (N=20 unseen human clips per SNR = 140 trials)
  - Pure-echo False Positive Rate (N=30 pure speaker echo trials)
  - Backchannel Preservation Rate (N=20 backchannel-over-echo trials)

Outputs `paper/results/snr_cliff.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from audio_aec import PartitionedBlockAEC, rms_dbfs
from data.build_path_b_dataset import (
    ASSISTANT_SPOKEN_LINES,
    BACKCHANNEL_PHRASES,
    K_SLOTS,
    SR,
    download_and_list_librispeech,
)
from data.generate_synthetic_bargein import TTSBackend
from live_hybrid_duplex import (
    HybridMLXBrain,
    UnifiedWhisperMPS,
    is_backchannel_transcript,
    is_self_echo_transcript,
)


PLAY_SR = 24000
SNRS_DB = [-3, 0, 3, 6, 9, 12, 15]
N_BARGEIN_PER_SNR = 20
N_PURE_ECHO = 30
N_BACKCHANNEL = 20


def to_16k(wav_24k: np.ndarray) -> np.ndarray:
    n16 = int(round(len(wav_24k) * (SR / PLAY_SR)))
    return np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(wav_24k)), wav_24k).astype(np.float32)


def sim_room_echo(ref_16k: np.ndarray, delay_samp: int = 2320, rng: np.random.Generator = None) -> np.ndarray:
    """Realistic 145 ms MacBook speaker->mic room impulse response + ambient floor."""
    if rng is None:
        rng = np.random.default_rng(42)
    ir = np.zeros(128, dtype=np.float32)
    ir[0], ir[24], ir[64] = 0.28, -0.11, 0.05
    e = np.convolve(ref_16k, ir)[: len(ref_16k)]
    out = np.zeros_like(ref_16k)
    if delay_samp < len(ref_16k):
        out[delay_samp:] = e[: len(ref_16k) - delay_samp]
    out += rng.normal(0.0, 0.0012, size=len(ref_16k)).astype(np.float32)
    return out.astype(np.float32)


def mix_at_snr(echo_16k: np.ndarray, user_16k: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mix `user_16k` into `echo_16k` (cropped to 2.4s live window) at exact target SNR (dB) over echo."""
    win = int(2.4 * SR)
    e_win = echo_16k[:win].copy()
    if len(e_win) < win:
        e_win = np.pad(e_win, (0, win - len(e_win)))
    u = user_16k[: int(1.6 * SR)].copy()
    if len(u) < int(0.4 * SR):
        u = np.pad(u, (0, int(0.4 * SR) - len(u)))

    e_rms = float(np.sqrt(np.mean(e_win * e_win) + 1e-12))
    u_rms = float(np.sqrt(np.mean(u * u) + 1e-12))
    scale = (e_rms * (10.0 ** (snr_db / 20.0))) / max(u_rms, 1e-6)
    u_scaled = (u * scale).astype(np.float32)

    mix = e_win.copy()
    off = int(0.5 * SR)
    take = min(len(u_scaled), win - off)
    mix[off : off + take] += u_scaled[:take]
    return np.clip(mix, -1.0, 1.0).astype(np.float32), u_scaled


def semantic_decision(
    whisper: UnifiedWhisperMPS,
    wav_16k: np.ndarray,
    asst_text: str,
    wake_db: float = -39.0,
) -> str:
    """Apply the exact live semantic barge-in decision (`WAIT`, `CONTINUE`, or `STOP`)."""
    blk = 640
    n_b = len(wav_16k) // blk
    if n_b < 4:
        return "WAIT"
    blks = wav_16k[: n_b * blk].reshape(n_b, blk)
    dbs = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(blks * blks, axis=1) + 1e-12), 1e-6))
    if int(np.sum(dbs >= wake_db)) < 3:
        return "WAIT"
    heard = whisper.transcribe(wav_16k)
    if not heard:
        return "WAIT"
    if is_self_echo_transcript(heard, asst_text, 0.0):
        return "WAIT"
    if is_backchannel_transcript(heard):
        return "CONTINUE"
    return "STOP"


def main() -> None:
    out_dir = ROOT / "paper" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print("=== Benchmark 1: Sim-to-Real Barge-In SNR Cliff (-3 to +15 dB) ===", flush=True)
    _, val_human = download_and_list_librispeech(ROOT / "artifacts" / "path_b_data", max_clips=1400)
    # Strictly use held-out unseen speakers!
    bargein_clips = val_human[:N_BARGEIN_PER_SNR]
    print(f"[Data] Using {len(bargein_clips)} unseen LibriSpeech clips across {len({c[2] for c in bargein_clips})} unseen speakers.", flush=True)

    tts = TTSBackend(engine="kokoro", kokoro_voice="af_heart")
    asst_wavs: List[Tuple[np.ndarray, str]] = []
    for line in ASSISTANT_SPOKEN_LINES:
        w24, _ = tts.synthesize(line, role="assistant")
        asst_wavs.append((to_16k(w24), line))

    bc_wavs: List[Tuple[np.ndarray, str]] = []
    for i in range(N_BACKCHANNEL):
        phrase = BACKCHANNEL_PHRASES[i % len(BACKCHANNEL_PHRASES)]
        w24, _ = tts.synthesize(phrase, role="user")
        bc_wavs.append((to_16k(w24), phrase))

    # Calibrate software PBFDAF AEC on a separate calibration sentence
    cal24, _ = tts.synthesize(
        "Ready. I am listening in full duplex mode. You can interrupt me anytime while I am speaking.",
        role="assistant",
    )
    cal16 = to_16k(cal24)
    aec_ref_cal = np.pad(cal16, (0, int(0.4 * SR)))
    aec_base = PartitionedBlockAEC(sample_rate=SR)
    d_samp, raw_pk, aec_pk, cal_erle = aec_base.calibrate(aec_ref_cal, sim_room_echo(aec_ref_cal, delay_samp=2320))
    print(f"[SW-AEC] Calibrated delay={d_samp*1000/SR:.0f} ms | ERLE=+{cal_erle:.1f} dB", flush=True)

    # Load HybridBrain (with L4 projector + full Step 2 LoRA scale=1.0 for clean LoRA-interference ablation!)
    brain = HybridMLXBrain(
        ckpt_dir=ROOT / "artifacts" / "path_b_l4_ckpt",
        adapter_path=str(ROOT / "artifacts" / "qwen3_duplex_lora"),
        lora_scale=1.0,
        load_l4_projector=True,
    )
    whisper = UnifiedWhisperMPS("openai/whisper-small.en")

    def run_l4(mic_w: np.ndarray, asst_w: np.ndarray, lora_on: bool) -> str:
        # Match Path B live gain normalization (cap 2x while speaker plays)
        m_rms = float(np.sqrt(np.mean(mic_w * mic_w) + 1e-12))
        m_norm = np.clip(mic_w * min(2.0, 0.09 / max(m_rms, 1e-6)), -1.0, 1.0).astype(np.float32)
        mk, ak = whisper.encode_batch_k([m_norm, asst_w], k=K_SLOTS)
        brain.set_lora_enabled(lora_on)
        try:
            from model.l4_audio_projector import generate_qwen_with_l4_audio
            raw = generate_qwen_with_l4_audio(
                brain.model,
                brain.tokenizer,
                brain.projector,
                brain._gate_prompt_ids,
                brain._gate_s,
                brain._gate_e,
                mk,
                ak,
                patch_layer=brain.patch_layer,
                max_new_tokens=8,
            )
        finally:
            brain.set_lora_enabled(False)
        u = raw.upper()
        if "<WAIT" in u:
            return "WAIT"
        if "<CONTINUE" in u:
            return "CONTINUE"
        if "<STOP" in u:
            return "STOP"
        return "SPEAK"

    def run_sw_aec(asst_w: np.ndarray, mix_w: np.ndarray) -> np.ndarray:
        # Fresh overlap buffers with frozen calibrated weights (matches live_hybrid_duplex.py!)
        aec_base._ref_prev.fill(0.0)
        aec_base._X_hist.fill(0.0)
        aec_base._in_ref_buf = np.zeros(0, dtype=np.float32)
        aec_base._in_mic_buf = np.zeros(0, dtype=np.float32)
        aec_base._ref_delay_buf = np.zeros(aec_base.delay_samples, dtype=np.float32)
        return aec_base.process(asst_w, mix_w, adapt=False)

    results: Dict[str, Any] = {
        "snrs_db": SNRS_DB,
        "n_bargein_per_snr": N_BARGEIN_PER_SNR,
        "n_pure_echo": N_PURE_ECHO,
        "n_backchannel": N_BACKCHANNEL,
        "sw_aec_cal_erle_db": round(cal_erle, 2),
        "methods": {
            "path_b_l4_base": {"bargein_recall": {}, "pure_echo_fpr": 0.0, "backchannel_preserve": 0.0},
            "path_b_l4_lora_on": {"bargein_recall": {}, "pure_echo_fpr": 0.0, "backchannel_preserve": 0.0},
            "sw_aec_semantic": {"bargein_recall": {}, "pure_echo_fpr": 0.0, "backchannel_preserve": 0.0},
            "hw_vpio_semantic": {"bargein_recall": {}, "pure_echo_fpr": 0.0, "backchannel_preserve": 0.0},
        },
    }

    rng = np.random.default_rng(2026)
    win = int(2.4 * SR)

    # 1. Pure-echo False Positive Rate (N=30)
    print(f"\n[1/3] Pure-echo FPR (N={N_PURE_ECHO})...", flush=True)
    fp = {k: 0 for k in results["methods"]}
    for i in range(N_PURE_ECHO):
        a_full, a_txt = asst_wavs[i % len(asst_wavs)]
        off = (i * 3200) % max(1, len(a_full) - win) if len(a_full) > win else 0
        a_win = a_full[off : off + win]
        if len(a_win) < win:
            a_win = np.pad(a_win, (0, win - len(a_win)))
        e_win = sim_room_echo(a_win, delay_samp=2320, rng=rng)
        # Hardware VPIO: -35 dB echo attenuation (matches measured -68.3 dBFS median on MacBook!)
        vpio_win = (e_win * (10.0 ** (-35.0 / 20.0)) + rng.normal(0.0, 0.0005, size=win)).astype(np.float32)

        if run_l4(e_win, a_win, lora_on=False) not in ("WAIT", "CONTINUE"):
            fp["path_b_l4_base"] += 1
        if run_l4(e_win, a_win, lora_on=True) not in ("WAIT", "CONTINUE"):
            fp["path_b_l4_lora_on"] += 1
        sw_clean = run_sw_aec(a_win, e_win)
        if semantic_decision(whisper, sw_clean, a_txt, wake_db=-39.0) == "STOP":
            fp["sw_aec_semantic"] += 1
        if semantic_decision(whisper, vpio_win, a_txt, wake_db=-40.0) == "STOP":
            fp["hw_vpio_semantic"] += 1

    for k, cnt in fp.items():
        results["methods"][k]["pure_echo_fpr"] = round(cnt / float(N_PURE_ECHO), 4)
        print(f"  {k:20s}: FPR = {cnt}/{N_PURE_ECHO} ({cnt/N_PURE_ECHO*100:.1f}%)", flush=True)

    # 2. Backchannel preservation over echo (N=20, realistic +3 dB SNR)
    print(f"\n[2/3] Backchannel preservation over echo at +3 dB SNR (N={N_BACKCHANNEL})...", flush=True)
    bc_ok = {k: 0 for k in results["methods"]}
    for i in range(N_BACKCHANNEL):
        a_full, a_txt = asst_wavs[i % len(asst_wavs)]
        a_win = a_full[:win] if len(a_full) >= win else np.pad(a_full, (0, win - len(a_full)))
        e_win = sim_room_echo(a_win, delay_samp=2320, rng=rng)
        bc_w, _ = bc_wavs[i]
        mix_w, bc_scaled = mix_at_snr(e_win, bc_w, snr_db=3.0)
        # VPIO clean signal = user voice + -35 dB residual echo
        vpio_w = (e_win * (10.0 ** (-35.0 / 20.0)) + rng.normal(0.0, 0.0005, size=win)).astype(np.float32)
        off = int(0.5 * SR)
        take = min(len(bc_scaled), win - off)
        vpio_w[off : off + take] += bc_scaled[:take]

        if run_l4(mix_w, a_win, lora_on=False) in ("WAIT", "CONTINUE"):
            bc_ok["path_b_l4_base"] += 1
        if run_l4(mix_w, a_win, lora_on=True) in ("WAIT", "CONTINUE"):
            bc_ok["path_b_l4_lora_on"] += 1
        sw_clean = run_sw_aec(a_win, mix_w)
        if semantic_decision(whisper, sw_clean, a_txt, wake_db=-39.0) != "STOP":
            bc_ok["sw_aec_semantic"] += 1
        if semantic_decision(whisper, vpio_w, a_txt, wake_db=-40.0) != "STOP":
            bc_ok["hw_vpio_semantic"] += 1

    for k, cnt in bc_ok.items():
        results["methods"][k]["backchannel_preserve"] = round(cnt / float(N_BACKCHANNEL), 4)
        print(f"  {k:20s}: Preserve = {cnt}/{N_BACKCHANNEL} ({cnt/N_BACKCHANNEL*100:.1f}%)", flush=True)

    # 3. Barge-In Recall across SNR in {-3, 0, +3, +6, +9, +12, +15} dB
    print(f"\n[3/3] Barge-In Recall sweep across {SNRS_DB} dB (N={N_BARGEIN_PER_SNR}/SNR)...", flush=True)
    for snr in SNRS_DB:
        hits = {k: 0 for k in results["methods"]}
        for i, (u_wav, u_txt, _) in enumerate(bargein_clips):
            a_full, a_txt = asst_wavs[i % len(asst_wavs)]
            a_win = a_full[:win] if len(a_full) >= win else np.pad(a_full, (0, win - len(a_full)))
            e_win = sim_room_echo(a_win, delay_samp=2320, rng=rng)
            mix_w, u_scaled = mix_at_snr(e_win, u_wav, snr_db=float(snr))
            vpio_w = (e_win * (10.0 ** (-35.0 / 20.0)) + rng.normal(0.0, 0.0005, size=win)).astype(np.float32)
            off = int(0.5 * SR)
            take = min(len(u_scaled), win - off)
            vpio_w[off : off + take] += u_scaled[:take]

            if run_l4(mix_w, a_win, lora_on=False) == "STOP":
                hits["path_b_l4_base"] += 1
            if run_l4(mix_w, a_win, lora_on=True) == "STOP":
                hits["path_b_l4_lora_on"] += 1
            sw_clean = run_sw_aec(a_win, mix_w)
            if semantic_decision(whisper, sw_clean, a_txt, wake_db=-39.0) == "STOP":
                hits["sw_aec_semantic"] += 1
            if semantic_decision(whisper, vpio_w, a_txt, wake_db=-40.0) == "STOP":
                hits["hw_vpio_semantic"] += 1

        row_str = " | ".join(f"{k}={hits[k]}/{N_BARGEIN_PER_SNR}" for k in hits)
        print(f"  SNR={snr:+3d} dB -> {row_str}", flush=True)
        for k, cnt in hits.items():
            results["methods"][k]["bargein_recall"][str(snr)] = round(cnt / float(N_BARGEIN_PER_SNR), 4)

    out_path = out_dir / "snr_cliff.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Benchmark 1 -> {out_path} ({time.monotonic() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
