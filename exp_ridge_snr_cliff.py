"""Experiment #4: Acoustic Noise / SNR Cliff Robustness Benchmark
Zero-Gradient Mid-Layer Ridge (`L=3`, clean-fit ONLY) vs. Full Whisper ASR Cascade
across SNR in {Clean, +20 dB, +10 dB, +5 dB, 0 dB} pink ambient noise.

Uses our ALREADY SOLVED `N=10,500` `whisper-large-v3-turbo` Ridge checkpoints
(`artifacts/ridge_scale_turbo_14k/ridge_N10500.npz`) — ZERO retraining on noise!
Evaluates BOTH pipelines on the EXACT SAME noisy waveforms across:
  - 30 Held-Out Spoken QA
  - 10 Held-Out Voice Intents
  - 50 Strictly Unseen LibriSpeech Human Speakers (Verbatim Repeat WF1, CF1, WAcc)
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np
import torch

from data.generate_synthetic_bargein import TTSBackend
from exp_l5_ridge_audio import HELD_OUT_INTENTS, HELD_OUT_QA
from exp_ridge_encoder_scaling import build_mid_last_win3
from exp_ridge_extract_cache import SR, load_librispeech_splits
from exp_ridge_scale_ablation import LLMBackend, compute_repeat_metrics, get_test_k


def add_pink_noise_at_snr(wav: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """Add deterministic 1/f pink ambient noise calibrated to exact active-speech SNR (dB)."""
    if not math.isfinite(snr_db):
        return wav.astype(np.float32)
    rng = np.random.default_rng(seed)
    n = len(wav)
    white = rng.standard_normal(n).astype(np.float32)
    # 1/f pink shaping in frequency domain
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    spec = np.fft.rfft(white)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    sig_rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-8)
    noi_rms = float(np.sqrt(np.mean(pink.astype(np.float64) ** 2)) + 1e-8)
    target_noi_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    noisy = wav + pink * (target_noi_rms / noi_rms)
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def main() -> None:
    t_all = time.monotonic()
    ckpt_path = Path("artifacts/ridge_scale_turbo_14k/ridge_N10500.npz")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    ckpt = np.load(ckpt_path)
    W_last = ckpt["W_q35_last"]
    xm_last = ckpt["xm_q35_last"]
    ym_last = ckpt["ym_q35_last"]
    ref_norm_last, avg_fpt_last = float(ckpt["ref_q35_last"][0]), float(ckpt["ref_q35_last"][1])

    W_full = ckpt["W_q35_full"]
    xm_full = ckpt["xm_q35_full"]
    ym_full = ckpt["ym_q35_full"]
    dg_full = ckpt["dg_q35_full"]
    ref_norm_full, avg_fpt_full = float(ckpt["ref_q35_full"][0]), float(ckpt["ref_q35_full"][1])

    # 1. Load clean 40 QA/Int + 50 unseen LibriSpeech wavs
    test_qa_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_qa_texts = [item["spoken"] for item in test_qa_items]
    tts = TTSBackend(engine="kokoro", kokoro_voice="af_heart")
    clean_qa_wavs: List[np.ndarray] = []
    for idx, txt in enumerate(test_qa_texts):
        role = "assistant" if (idx % 2 == 0) else "user"
        wav_24k, _ = tts.synthesize(txt, role=role)
        n16 = max(320, int(round(len(wav_24k) * (16000.0 / 24000.0))))
        w16 = np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(wav_24k)), wav_24k).astype(np.float32)
        clean_qa_wavs.append(w16)
    del tts
    gc.collect()

    _, libri_val = load_librispeech_splits(max_train=10, max_val=50)
    clean_libri_wavs = [x[0] for x in libri_val]
    test_libri_texts = [x[1] for x in libri_val]

    snr_levels = [
        ("clean", float("inf")),
        ("+20dB", 20.0),
        ("+10dB", 10.0),
        ("+5dB", 5.0),
        ("0dB", 0.0),
    ]

    # 2. Run Whisper-large-v3-turbo FIRST (BOTH encoder features AND full ASR transcripts on same noisy wavs!)
    print("=== [1/2] Extracting Whisper-large-v3-turbo encoder features + ASR transcripts across SNRs ===", flush=True)
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
    w_full = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", dtype=dtype).to(device).eval()

    per_snr_data: Dict[str, Any] = {}
    for snr_label, snr_db in snr_levels:
        t0 = time.monotonic()
        qa_noisy = [add_pink_noise_at_snr(w, snr_db, seed=1000 + i) for i, w in enumerate(clean_qa_wavs)]
        lb_noisy = [add_pink_noise_at_snr(w, snr_db, seed=2000 + i) for i, w in enumerate(clean_libri_wavs)]

        def _run_whisper_both(wavs: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
            mids, lasts, hyps = [], [], []
            bs = 10
            for s in range(0, len(wavs), bs):
                b = wavs[s : s + bs]
                nfs = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in b]
                mel = proc.feature_extractor(b, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
                with torch.no_grad():
                    enc_out = w_full.model.encoder(mel, output_hidden_states=True)
                    hm = enc_out.hidden_states[24].cpu().numpy().astype(np.float16)
                    hl = enc_out.last_hidden_state.cpu().numpy().astype(np.float16)
                    gen_ids = w_full.generate(
                        input_features=mel,
                        language="en",
                        task="transcribe",
                        max_new_tokens=48,
                        do_sample=False,
                    )
                    texts = proc.batch_decode(gen_ids, skip_special_tokens=True)
                for bi, nf in enumerate(nfs):
                    mids.append(hm[bi, :nf, :])
                    lasts.append(hl[bi, :nf, :])
                    hyps.append(texts[bi].strip())
            return mids, lasts, hyps

        qa_m, qa_l, qa_asr = _run_whisper_both(qa_noisy)
        lb_m, lb_l, lb_asr = _run_whisper_both(lb_noisy)
        asr_lb_metrics = [compute_repeat_metrics(ref, hyp) for ref, hyp in zip(test_libri_texts, lb_asr)]
        per_snr_data[snr_label] = {
            "snr_db": None if not math.isfinite(snr_db) else snr_db,
            "qa_mid": qa_m,
            "qa_last": qa_l,
            "qa_asr": qa_asr,
            "lb_mid": lb_m,
            "lb_last": lb_l,
            "lb_asr": lb_asr,
            "asr_direct_wf1": round(100.0 * float(np.mean([m["word_f1"] for m in asr_lb_metrics])), 1),
            "asr_direct_wacc": round(100.0 * float(np.mean([m["word_acc"] for m in asr_lb_metrics])), 1),
        }
        print(
            f"  [Whisper {snr_label:6s}] Done in {time.monotonic() - t0:.1f}s | "
            f"Direct ASR Libri50 WF1={per_snr_data[snr_label]['asr_direct_wf1']}% "
            f"WAcc={per_snr_data[snr_label]['asr_direct_wacc']}%",
            flush=True,
        )

    del w_full, proc
    if device == "mps":
        torch.mps.empty_cache()
    gc.collect()

    # 3. Evaluate BOTH ASR-Cascade AND Clean-Fit Zero-Gradient L=3 Ridge inside frozen Qwen3.5-4B
    print("\n=== [2/2] Evaluating ASR Cascade vs. Clean-Fit L=3 Ridge inside Qwen3.5-4B ===", flush=True)
    q35 = LLMBackend("mlx-community/Qwen3.5-4B-MLX-4bit", "qwen35")
    n_qa, n_int = len(HELD_OUT_QA), len(HELD_OUT_INTENTS)
    rows = []

    for snr_label, _ in snr_levels:
        pk = per_snr_data[snr_label]

        # A. Full ASR Cascade -> Qwen3.5-4B
        c_qa, c_int = 0, 0
        for i, item in enumerate(test_qa_items):
            resp = q35.generate_text_oracle(pk["qa_asr"][i], q35.qa_prefix, q35.qa_suffix, max_new_tokens=28)
            ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
            if i < n_qa:
                c_qa += int(ok)
            else:
                c_int += int(ok)
        c_wf1, c_cf1, c_wacc = [], [], []
        for ref_txt, asr_txt in zip(test_libri_texts, pk["lb_asr"]):
            resp = q35.generate_text_oracle(asr_txt, q35.rep_prefix, q35.rep_suffix, max_new_tokens=36)
            m = compute_repeat_metrics(ref_txt, resp)
            c_wf1.append(m["word_f1"])
            c_cf1.append(m["content_f1"])
            c_wacc.append(m["word_acc"])

        # B. Clean-Fit Zero-Gradient L=3 Ridge (`last1280 / l2`)
        r1_qa, r1_int = 0, 0
        for i, item in enumerate(test_qa_items):
            k_t = get_test_k(pk["qa_last"][i].shape[0], "token_aligned", avg_fpt_last)
            X_t = build_mid_last_win3(pk["qa_mid"][i], pk["qa_last"][i], k_t)[:, 2560:3840]
            Y_hat = (X_t - xm_last) @ W_last + ym_last
            Y_hat = (Y_hat * (ref_norm_last / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)
            resp = q35.generate_with_patch(q35.qa_prefix, q35.qa_suffix, 3, Y_hat, max_new_tokens=28)
            ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
            if i < n_qa:
                r1_qa += int(ok)
            else:
                r1_int += int(ok)
        r1_wf1, r1_cf1, r1_wacc = [], [], []
        for i, ref_txt in enumerate(test_libri_texts):
            k_t = get_test_k(pk["lb_last"][i].shape[0], "token_aligned", avg_fpt_last)
            X_t = build_mid_last_win3(pk["lb_mid"][i], pk["lb_last"][i], k_t)[:, 2560:3840]
            Y_hat = (X_t - xm_last) @ W_last + ym_last
            Y_hat = (Y_hat * (ref_norm_last / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)
            resp = q35.generate_with_patch(q35.rep_prefix, q35.rep_suffix, 3, Y_hat, max_new_tokens=36)
            m = compute_repeat_metrics(ref_txt, resp)
            r1_wf1.append(m["word_f1"])
            r1_cf1.append(m["content_f1"])
            r1_wacc.append(m["word_acc"])

        # C. Clean-Fit Zero-Gradient L=3 Ridge (`full5120 / per_dim`)
        r2_qa, r2_int = 0, 0
        for i, item in enumerate(test_qa_items):
            k_t = get_test_k(pk["qa_last"][i].shape[0], "token_aligned", avg_fpt_full)
            X_t = build_mid_last_win3(pk["qa_mid"][i], pk["qa_last"][i], k_t)
            Y_hat = ((X_t - xm_full) @ W_full) * dg_full + ym_full
            Y_hat = (Y_hat * (ref_norm_full / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)
            resp = q35.generate_with_patch(q35.qa_prefix, q35.qa_suffix, 3, Y_hat, max_new_tokens=28)
            ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
            if i < n_qa:
                r2_qa += int(ok)
            else:
                r2_int += int(ok)
        r2_wf1, r2_cf1, r2_wacc = [], [], []
        for i, ref_txt in enumerate(test_libri_texts):
            k_t = get_test_k(pk["lb_last"][i].shape[0], "token_aligned", avg_fpt_full)
            X_t = build_mid_last_win3(pk["lb_mid"][i], pk["lb_last"][i], k_t)
            Y_hat = ((X_t - xm_full) @ W_full) * dg_full + ym_full
            Y_hat = (Y_hat * (ref_norm_full / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))).astype(np.float32)
            resp = q35.generate_with_patch(q35.rep_prefix, q35.rep_suffix, 3, Y_hat, max_new_tokens=36)
            m = compute_repeat_metrics(ref_txt, resp)
            r2_wf1.append(m["word_f1"])
            r2_cf1.append(m["content_f1"])
            r2_wacc.append(m["word_acc"])

        mx.clear_cache()
        row = {
            "snr": snr_label,
            "snr_db": pk["snr_db"],
            "asr_direct_wf1": pk["asr_direct_wf1"],
            "asr_direct_wacc": pk["asr_direct_wacc"],
            "cascade": {
                "qa_pass": c_qa, "qa_pct": round(100.0 * c_qa / n_qa, 1),
                "int_pass": c_int, "int_pct": round(100.0 * c_int / n_int, 1),
                "wf1": round(100.0 * float(np.mean(c_wf1)), 1),
                "cf1": round(100.0 * float(np.mean(c_cf1)), 1),
                "wacc": round(100.0 * float(np.mean(c_wacc)), 1),
            },
            "ridge_last1280_l2": {
                "qa_pass": r1_qa, "qa_pct": round(100.0 * r1_qa / n_qa, 1),
                "int_pass": r1_int, "int_pct": round(100.0 * r1_int / n_int, 1),
                "wf1": round(100.0 * float(np.mean(r1_wf1)), 1),
                "cf1": round(100.0 * float(np.mean(r1_cf1)), 1),
                "wacc": round(100.0 * float(np.mean(r1_wacc)), 1),
            },
            "ridge_full5120_perdim": {
                "qa_pass": r2_qa, "qa_pct": round(100.0 * r2_qa / n_qa, 1),
                "int_pass": r2_int, "int_pct": round(100.0 * r2_int / n_int, 1),
                "wf1": round(100.0 * float(np.mean(r2_wf1)), 1),
                "cf1": round(100.0 * float(np.mean(r2_cf1)), 1),
                "wacc": round(100.0 * float(np.mean(r2_wacc)), 1),
            },
        }
        rows.append(row)
        print(
            f"  [SNR={snr_label:5s}] Cascade: QA={c_qa:2d}/30 ({row['cascade']['qa_pct']:5.1f}%) Int={c_int:2d}/10 WF1={row['cascade']['wf1']:5.1f}% | "
            f"Ridge-1280: QA={r1_qa:2d}/30 ({row['ridge_last1280_l2']['qa_pct']:5.1f}%) Int={r1_int:2d}/10 WF1={row['ridge_last1280_l2']['wf1']:5.1f}% | "
            f"Ridge-5120: QA={r2_qa:2d}/30 ({row['ridge_full5120_perdim']['qa_pct']:5.1f}%) Int={r2_int:2d}/10 WF1={row['ridge_full5120_perdim']['wf1']:5.1f}%",
            flush=True,
        )

    q35.unload()
    out_dir = Path("artifacts/ridge_snr_cliff")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    payload = {
        "encoder": "openai/whisper-large-v3-turbo",
        "llm": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "ridge_checkpoint": str(ckpt_path),
        "noise_type": "1/f pink ambient noise",
        "snr_rows": rows,
        "total_sec": round(time.monotonic() - t_all, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== DONE Experiment #4! Saved -> {out_path} ({payload['total_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
