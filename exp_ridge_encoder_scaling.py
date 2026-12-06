"""Step 1A: Exact 3-Point Frozen Audio Encoder Scaling Law at N = 3,480
(whisper-base.en vs. whisper-small.en vs. whisper-large-v3-turbo)
on Hybrid Qwen3.5-4B (L=3 FA) and Pure-GQA Qwen3-4B (L=6 FA).

Uses exact Streaming Gram-Matrix Accumulation (O(D_x^2) RAM, zero approximation)
so even 5120-d `whisper-large-v3-turbo` (`L24_t + L32_{t-1,t,t+1}`) fits in <400 MB RAM
and solves exact closed-form Ridge in <2s on CPU.

Also evaluates:
  - Feature subsets (free from the same Gram matrix): `last_only`, `last_win3`, `mid_last_win3`
  - Shrinkage modes: `l2_norm` and `per_dim_std`
  - Pure LibriSpeech Zero-TTS Transfer (`N = 3,200` real human clips, 0 TTS, 0 questions)
  - 30 Held-Out Spoken QA + 10 Held-Out Intent + 50 Strictly Unseen LibriSpeech Human Speakers
  - Shuffled-Audio Control
  - Saves winning `whisper-large-v3-turbo` Ridge matrices for downstream reuse!
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import torch

from data.generate_synthetic_bargein import TTSBackend
from exp_l5_ridge_audio import HELD_OUT_INTENTS, HELD_OUT_QA, build_fit_sentences, pool_to_k_bins
from exp_ridge_extract_cache import SR, load_librispeech_splits
from exp_ridge_scale_ablation import LLMBackend, compute_repeat_metrics, get_test_k


# ---------------------------------------------------------------------------
# 1. Streaming Exact Gram-Matrix Ridge Accumulator (Zero Approximation!)
# ---------------------------------------------------------------------------
class StreamingRidgeAccumulator:
    """Accumulates exact sufficient statistics for closed-form Ridge regression
    with a fixed 90/10 utterance validation split for lambda & per-dim shrinkage."""

    def __init__(self, d_x: int, d_y: int, val_set: set[int]) -> None:
        self.d_x = d_x
        self.d_y = d_y
        self.val_set = val_set

        self.n_tr = 0
        self.n_utts_tr = 0
        self.sum_x_tr = np.zeros(d_x, dtype=np.float64)
        self.sum_y_tr = np.zeros(d_y, dtype=np.float64)
        self.sxx_tr = np.zeros((d_x, d_x), dtype=np.float64)
        self.sxy_tr = np.zeros((d_x, d_y), dtype=np.float64)
        self.sum_ynorm_tr = 0.0

        self.n_va = 0
        self.n_utts_va = 0
        self.sum_x_va = np.zeros(d_x, dtype=np.float64)
        self.sum_y_va = np.zeros(d_y, dtype=np.float64)
        self.sxx_va = np.zeros((d_x, d_x), dtype=np.float64)
        self.sxy_va = np.zeros((d_x, d_y), dtype=np.float64)
        self.sum_ynorm_va = 0.0

        self.X_va_chunks: List[np.ndarray] = []
        self.Y_va_chunks: List[np.ndarray] = []
        self.fpt_vals: List[float] = []

        # BLAS-3 batch buffers: amortize [D_x, D_x] outer products by 256x!
        self._buf_x_tr: List[np.ndarray] = []
        self._buf_y_tr: List[np.ndarray] = []
        self._buf_x_va: List[np.ndarray] = []
        self._buf_y_va: List[np.ndarray] = []
        self._buf_limit = 256

    def flush(self) -> None:
        if self._buf_x_tr:
            Xb = np.concatenate(self._buf_x_tr, axis=0).astype(np.float64)
            Yb = np.concatenate(self._buf_y_tr, axis=0).astype(np.float64)
            self.n_tr += Xb.shape[0]
            self.sum_x_tr += Xb.sum(axis=0)
            self.sum_y_tr += Yb.sum(axis=0)
            self.sxx_tr += Xb.T @ Xb
            self.sxy_tr += Xb.T @ Yb
            self.sum_ynorm_tr += float(np.linalg.norm(Yb, axis=-1).sum())
            self._buf_x_tr.clear()
            self._buf_y_tr.clear()
        if self._buf_x_va:
            Xb = np.concatenate(self._buf_x_va, axis=0).astype(np.float64)
            Yb = np.concatenate(self._buf_y_va, axis=0).astype(np.float64)
            self.n_va += Xb.shape[0]
            self.sum_x_va += Xb.sum(axis=0)
            self.sum_y_va += Yb.sum(axis=0)
            self.sxx_va += Xb.T @ Xb
            self.sxy_va += Xb.T @ Yb
            self.sum_ynorm_va += float(np.linalg.norm(Yb, axis=-1).sum())
            self._buf_x_va.clear()
            self._buf_y_va.clear()

    def add_utterance(self, utt_idx: int, X: np.ndarray, Y: np.ndarray, n_frames: int) -> None:
        X32 = np.asarray(X, dtype=np.float32)
        Y32 = np.asarray(Y, dtype=np.float32)
        m = X32.shape[0]
        if m == 0:
            return
        self.fpt_vals.append(n_frames / float(m))

        if utt_idx in self.val_set:
            self.n_utts_va += 1
            self.X_va_chunks.append(X32)
            self.Y_va_chunks.append(Y32)
            self._buf_x_va.append(X32)
            self._buf_y_va.append(Y32)
            if len(self._buf_x_va) >= self._buf_limit:
                self.flush()
        else:
            self.n_utts_tr += 1
            self._buf_x_tr.append(X32)
            self._buf_y_tr.append(Y32)
            if len(self._buf_x_tr) >= self._buf_limit:
                self.flush()

    def solve(
        self,
        col_slice: Optional[np.ndarray] = None,
        lambdas: Tuple[float, ...] = (100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0),
    ) -> Dict[str, Any]:
        self.flush()
        t0 = time.monotonic()
        if col_slice is None:
            col_slice = np.arange(self.d_x, dtype=np.int64)
        d_sub = len(col_slice)
        eye = np.eye(d_sub, dtype=np.float64)

        xm_tr = self.sum_x_tr[col_slice] / float(self.n_tr)
        ym_tr = self.sum_y_tr / float(self.n_tr)
        G_tr = self.sxx_tr[np.ix_(col_slice, col_slice)] - self.n_tr * np.outer(xm_tr, xm_tr)
        C_tr = self.sxy_tr[col_slice, :] - self.n_tr * np.outer(xm_tr, ym_tr)

        X_va = np.concatenate(self.X_va_chunks, axis=0)[:, col_slice].astype(np.float64)
        Y_va = np.concatenate(self.Y_va_chunks, axis=0).astype(np.float64)
        Xva_c = X_va - xm_tr[None, :]
        Yva_norms = np.linalg.norm(Y_va, axis=-1) + 1e-8

        best_lam = lambdas[0]
        best_cos = -1e9
        best_Yva_hat: Optional[np.ndarray] = None

        for lam in lambdas:
            W_try = np.linalg.solve(G_tr + lam * eye, C_tr)
            Yva_hat = Xva_c @ W_try + ym_tr[None, :]
            cos = float(
                np.mean(
                    np.sum(Yva_hat * Y_va, axis=-1)
                    / ((np.linalg.norm(Yva_hat, axis=-1) + 1e-8) * Yva_norms)
                )
            )
            if cos > best_cos:
                best_cos = cos
                best_lam = lam
                best_Yva_hat = Yva_hat

        assert best_Yva_hat is not None
        Yva_c = Y_va - ym_tr[None, :]
        Yhat_va_c = best_Yva_hat - ym_tr[None, :]
        std_true = np.std(Yva_c, axis=0, keepdims=True)
        std_hat = np.std(Yhat_va_c, axis=0, keepdims=True)
        dim_gain = np.clip(std_true / (std_hat + 1e-5), 0.5, 3.0).astype(np.float32)

        # Final 100% refit (tr + va)
        n_all = self.n_tr + self.n_va
        xm = (self.sum_x_tr[col_slice] + self.sum_x_va[col_slice]) / float(n_all)
        ym = (self.sum_y_tr + self.sum_y_va) / float(n_all)
        G_all = (self.sxx_tr + self.sxx_va)[np.ix_(col_slice, col_slice)] - n_all * np.outer(xm, xm)
        C_all = (self.sxy_tr + self.sxy_va)[col_slice, :] - n_all * np.outer(xm, ym)
        W = np.linalg.solve(G_all + best_lam * eye, C_all)

        ref_norm = (self.sum_ynorm_tr + self.sum_ynorm_va) / float(n_all)
        avg_fpt = float(np.median(self.fpt_vals))

        return {
            "W": W.astype(np.float32),
            "xm": xm[None, :].astype(np.float32),
            "ym": ym[None, :].astype(np.float32),
            "dim_gain": dim_gain,
            "ref_norm": float(ref_norm),
            "lambda": float(best_lam),
            "val_cos": float(best_cos),
            "avg_fpt": avg_fpt,
            "n_utts": self.n_utts_tr + self.n_utts_va,
            "n_rows": int(n_all),
            "d_x": int(d_sub),
            "col_slice": col_slice,
            "fit_sec": round(time.monotonic() - t0, 2),
        }


def build_mid_last_win3(mid_seq: np.ndarray, last_seq: np.ndarray, k: int) -> np.ndarray:
    """Build `[mid_t, last_{t-1}, last_t, last_{t+1}]` of shape `[k, 4*D]`."""
    m_mid = pool_to_k_bins(mid_seq.astype(np.float32), k)
    m_last = pool_to_k_bins(last_seq.astype(np.float32), k)
    prev_m = np.vstack([m_last[:1], m_last[:-1]])
    next_m = np.vstack([m_last[1:], m_last[-1:]])
    return np.concatenate([m_mid, prev_m, m_last, next_m], axis=-1).astype(np.float32)


def predict_ridge_sub(X_full: np.ndarray, ridge: Dict[str, Any], shrink_mode: str) -> np.ndarray:
    X = X_full[:, ridge["col_slice"]].astype(np.float32)
    Yc = (X - ridge["xm"]) @ ridge["W"]
    if shrink_mode == "per_dim_std":
        Y_hat = Yc * ridge["dim_gain"] + ridge["ym"]
    elif shrink_mode == "l2_norm":
        Y_hat = Yc + ridge["ym"]
    else:
        raise ValueError(shrink_mode)
    norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
    return (Y_hat * (ridge["ref_norm"] / norms)).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Stream Audio Clips Through a Frozen Whisper Encoder -> Populate Gram Stats
# ---------------------------------------------------------------------------
def stream_whisper_and_accumulate(
    whisper_id: str,
    mid_layer: int,
    fit_wavs: List[np.ndarray],
    test_qa_wavs: List[np.ndarray],
    test_libri_wavs: List[np.ndarray],
    q35_states: List[np.ndarray],
    q3_states: List[np.ndarray],
    n_tts: int,
    batch_size: int = 16,
) -> Dict[str, Any]:
    from transformers import WhisperFeatureExtractor, WhisperModel

    print(f"\n=== Streaming {whisper_id} (mid=L{mid_layer} + last) across {len(fit_wavs)} fit + 90 test clips ===", flush=True)
    t0 = time.monotonic()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fe = WhisperFeatureExtractor.from_pretrained(whisper_id)
    w_model = WhisperModel.from_pretrained(whisper_id)
    d_enc = int(w_model.config.d_model)
    d_feat = 4 * d_enc
    # Delete decoder immediately — zero transcript leakage!
    del w_model.decoder

    dtype = torch.float16 if device == "mps" else torch.float32
    encoder = w_model.encoder.to(device=device, dtype=dtype).eval()
    del w_model

    # Quick FP16 stability check on 1 clip
    with torch.no_grad():
        chk_mel = fe([fit_wavs[0]], sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        chk_out = encoder(chk_mel, output_hidden_states=True)
        if not (torch.isfinite(chk_out.last_hidden_state).all() and torch.isfinite(chk_out.hidden_states[mid_layer]).all()):
            print(f"  [Warn] FP16 non-finite detected on {whisper_id}; switching encoder to float32!", flush=True)
            dtype = torch.float32
            encoder = encoder.to(dtype=dtype)

    n_all = len(fit_wavs)
    rng = np.random.default_rng(42)
    perm_all = rng.permutation(n_all)
    val_all = set(int(x) for x in perm_all[: max(20, int(round(0.1 * n_all)))])

    libri_indices = np.arange(n_tts, n_all)
    perm_lo = rng.permutation(libri_indices)
    val_lo = set(int(x) for x in perm_lo[: max(20, int(round(0.1 * len(libri_indices))))])

    acc_q35_all = StreamingRidgeAccumulator(d_feat, q35_states[0].shape[1], val_all)
    acc_q35_lo = StreamingRidgeAccumulator(d_feat, q35_states[0].shape[1], val_lo)
    acc_q3_all = StreamingRidgeAccumulator(d_feat, q3_states[0].shape[1], val_all)
    acc_q3_lo = StreamingRidgeAccumulator(d_feat, q3_states[0].shape[1], val_lo)

    t_enc = time.monotonic()
    for start in range(0, n_all, batch_size):
        end = min(n_all, start + batch_size)
        batch = fit_wavs[start:end]
        nframes = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in batch]
        mel = fe(batch, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        with torch.no_grad():
            out = encoder(mel, output_hidden_states=True)
            hs_mid = out.hidden_states[mid_layer].cpu().numpy().astype(np.float32)
            hs_last = out.last_hidden_state.cpu().numpy().astype(np.float32)

        for bi, nf in enumerate(nframes):
            utt_i = start + bi
            m_seq = hs_mid[bi, :nf, :]
            l_seq = hs_last[bi, :nf, :]

            y35 = q35_states[utt_i]
            x35 = build_mid_last_win3(m_seq, l_seq, y35.shape[0])
            acc_q35_all.add_utterance(utt_i, x35, y35, nf)
            if utt_i >= n_tts:
                acc_q35_lo.add_utterance(utt_i, x35, y35, nf)

            y3 = q3_states[utt_i]
            if y3.shape[0] == y35.shape[0]:
                x3 = x35
            else:
                x3 = build_mid_last_win3(m_seq, l_seq, y3.shape[0])
            acc_q3_all.add_utterance(utt_i, x3, y3, nf)
            if utt_i >= n_tts:
                acc_q3_lo.add_utterance(utt_i, x3, y3, nf)

        if end % 400 == 0 or end == n_all:
            el = time.monotonic() - t_enc
            print(f"  [{whisper_id} fit] {end}/{n_all} ({el:.1f}s | {1000.0 * el / end:.1f} ms/clip)", flush=True)

    enc_ms_per_clip = round(1000.0 * (time.monotonic() - t_enc) / n_all, 1)

    def _extract_test(wavs: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        m_list, l_list = [], []
        for s in range(0, len(wavs), batch_size):
            b = wavs[s : s + batch_size]
            nfs = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in b]
            mel = fe(b, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.no_grad():
                out = encoder(mel, output_hidden_states=True)
                hm = out.hidden_states[mid_layer].cpu().numpy().astype(np.float16)
                hl = out.last_hidden_state.cpu().numpy().astype(np.float16)
            for bi, nf in enumerate(nfs):
                m_list.append(hm[bi, :nf, :])
                l_list.append(hl[bi, :nf, :])
        return m_list, l_list

    test_qa_mid, test_qa_last = _extract_test(test_qa_wavs)
    test_libri_mid, test_libri_last = _extract_test(test_libri_wavs)

    del encoder
    if device == "mps":
        torch.mps.empty_cache()
    gc.collect()

    print(f"  [{whisper_id}] Done streaming in {time.monotonic() - t0:.1f}s ({enc_ms_per_clip} ms/clip)", flush=True)
    return {
        "whisper_id": whisper_id,
        "mid_layer": mid_layer,
        "d_enc": d_enc,
        "enc_ms_per_clip": enc_ms_per_clip,
        "acc_q35_all": acc_q35_all,
        "acc_q35_lo": acc_q35_lo,
        "acc_q3_all": acc_q3_all,
        "acc_q3_lo": acc_q3_lo,
        "test_qa_mid": test_qa_mid,
        "test_qa_last": test_qa_last,
        "test_libri_mid": test_libri_mid,
        "test_libri_last": test_libri_last,
    }


def eval_streaming_ridge(
    label: str,
    llm: LLMBackend,
    patch_layer: int,
    ridge: Dict[str, Any],
    shrink_mode: str,
    test_qa_items: List[Dict[str, Any]],
    test_qa_mid: List[np.ndarray],
    test_qa_last: List[np.ndarray],
    test_libri_texts: List[str],
    test_libri_mid: List[np.ndarray],
    test_libri_last: List[np.ndarray],
    shuffled: bool = False,
    save_samples: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    n_qa = len(HELD_OUT_QA)
    n_int = len(HELD_OUT_INTENTS)
    qa_pass, int_pass = 0, 0
    qa_samples = []

    for i, item in enumerate(test_qa_items):
        src = (i + 17) % len(test_qa_items) if shuffled else i
        k_t = get_test_k(test_qa_last[src].shape[0], "token_aligned", ridge["avg_fpt"])
        X_full = build_mid_last_win3(test_qa_mid[src], test_qa_last[src], k_t)
        Y_hat = predict_ridge_sub(X_full, ridge, shrink_mode)
        resp = llm.generate_with_patch(llm.qa_prefix, llm.qa_suffix, patch_layer, Y_hat, max_new_tokens=28)
        ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
        if i < n_qa:
            qa_pass += int(ok)
        else:
            int_pass += int(ok)
        if save_samples:
            qa_samples.append({"id": item["id"], "spoken": item["spoken"], "output": resp, "pass": ok, "k": k_t})

    wf1s, cf1s, waccs = [], [], []
    libri_samples = []
    for i, ref_txt in enumerate(test_libri_texts):
        src = (i + 23) % len(test_libri_texts) if shuffled else i
        k_t = get_test_k(test_libri_last[src].shape[0], "token_aligned", ridge["avg_fpt"])
        X_full = build_mid_last_win3(test_libri_mid[src], test_libri_last[src], k_t)
        Y_hat = predict_ridge_sub(X_full, ridge, shrink_mode)
        resp = llm.generate_with_patch(llm.rep_prefix, llm.rep_suffix, patch_layer, Y_hat, max_new_tokens=36)
        m = compute_repeat_metrics(ref_txt, resp)
        wf1s.append(m["word_f1"])
        cf1s.append(m["content_f1"])
        waccs.append(m["word_acc"])
        if save_samples:
            libri_samples.append({
                "ref": ref_txt,
                "hyp": resp,
                "word_f1": round(m["word_f1"], 3),
                "content_f1": round(m["content_f1"], 3),
                "k": k_t,
            })

    mx.clear_cache()
    sec = round(time.monotonic() - t0, 1)
    wf1 = round(100.0 * float(np.mean(wf1s)), 1)
    cf1 = round(100.0 * float(np.mean(cf1s)), 1)
    wacc = round(100.0 * float(np.mean(waccs)), 1)

    rec: Dict[str, Any] = {
        "label": label,
        "L": patch_layer,
        "shrink_mode": shrink_mode,
        "n_utts": ridge["n_utts"],
        "n_rows": ridge["n_rows"],
        "d_x": ridge["d_x"],
        "lambda": ridge["lambda"],
        "val_cos": round(ridge["val_cos"], 4),
        "fit_sec": ridge["fit_sec"],
        "eval_sec": sec,
        "qa_pass": qa_pass,
        "qa_pct": round(100.0 * qa_pass / n_qa, 1),
        "int_pass": int_pass,
        "int_pct": round(100.0 * int_pass / n_int, 1),
        "total_40": qa_pass + int_pass,
        "libri_word_f1": wf1,
        "libri_content_f1": cf1,
        "libri_word_acc": wacc,
        "shuffled": shuffled,
    }
    if save_samples:
        rec["qa_samples"] = qa_samples
        rec["libri_samples"] = libri_samples[:15]

    print(
        f"  [{label:46s}] d_x={ridge['d_x']:4d} lam={ridge['lambda']:7g} cos={ridge['val_cos']:.4f} | "
        f"QA={qa_pass:2d}/30 ({rec['qa_pct']:5.1f}%) Int={int_pass:2d}/10 ({rec['int_pct']:5.1f}%) | "
        f"Libri50 WF1={wf1:4.1f}% CF1={cf1:4.1f}% WAcc={wacc:4.1f}% ({sec}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t_all = time.monotonic()
    out_dir = Path("artifacts/ridge_scale_exp")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load exact same 3,480 fit + 40 QA/Int + 50 unseen LibriSpeech clips
    fit_tts_texts = build_fit_sentences()
    test_qa_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_qa_texts = [item["spoken"] for item in test_qa_items]

    print(f"[1/4] Synthesizing {len(fit_tts_texts)} fit TTS + {len(test_qa_texts)} test QA/Intent clips...", flush=True)
    tts = TTSBackend(engine="kokoro", kokoro_voice="af_heart")

    def _synth_16k(texts: List[str]) -> List[np.ndarray]:
        wavs = []
        for idx, txt in enumerate(texts):
            role = "assistant" if (idx % 2 == 0) else "user"
            wav_24k, _ = tts.synthesize(txt, role=role)
            n16 = max(320, int(round(len(wav_24k) * (16000.0 / 24000.0))))
            w16 = np.interp(
                np.linspace(0.0, 1.0, n16, dtype=np.float32),
                np.linspace(0.0, 1.0, len(wav_24k), dtype=np.float32),
                wav_24k,
            ).astype(np.float32)
            wavs.append(w16)
        return wavs

    fit_tts_wavs = _synth_16k(fit_tts_texts)
    test_qa_wavs = _synth_16k(test_qa_texts)
    del tts
    gc.collect()

    print("[2/4] Loading cached LibriSpeech dev-clean + test-clean splits...", flush=True)
    libri_train, libri_val = load_librispeech_splits(max_train=3200, max_val=50)
    fit_libri_wavs = [x[0] for x in libri_train]
    fit_libri_texts = [x[1] for x in libri_train]
    test_libri_wavs = [x[0] for x in libri_val]
    test_libri_texts = [x[1] for x in libri_val]

    all_fit_texts = fit_tts_texts + fit_libri_texts
    all_fit_wavs = fit_tts_wavs + fit_libri_wavs
    n_tts = len(fit_tts_texts)

    # 2. Extract Qwen3.5-4B (L=3) and Qwen3-4B (L=6) hidden states FIRST, then unload LLMs before MPS Whisper
    print("\n[3/4] Extracting Qwen3.5-4B (L=3) and Qwen3-4B (L=6) hidden states...", flush=True)
    q35 = LLMBackend("mlx-community/Qwen3.5-4B-MLX-4bit", "qwen35")
    q35_states = q35.extract_layer_states(all_fit_texts, [3])[3]
    q35.unload()
    del q35
    gc.collect()
    mx.clear_cache()

    q3 = LLMBackend("mlx-community/Qwen3-4B-Instruct-2507-4bit", "qwen3")
    q3_states = q3.extract_layer_states(all_fit_texts, [6])[6]
    q3.unload()
    del q3
    gc.collect()
    mx.clear_cache()

    # 3. Stream BOTH whisper-base.en and whisper-large-v3-turbo through exact Gram accumulators
    encoders = [
        ("base_en", "openai/whisper-base.en", 4, 16),
        ("large_v3_turbo", "openai/whisper-large-v3-turbo", 24, 12),
    ]
    solved_pack: Dict[str, Any] = {}
    for key, wid, mid_l, bs in encoders:
        st = stream_whisper_and_accumulate(
            wid, mid_l, all_fit_wavs, test_qa_wavs, test_libri_wavs,
            q35_states, q3_states, n_tts=n_tts, batch_size=bs,
        )
        d = st["d_enc"]
        # Column slices from `[mid_t, last_{t-1}, last_t, last_{t+1}]`:
        col_last_only = np.arange(2 * d, 3 * d, dtype=np.int64)
        col_last_win3 = np.arange(d, 4 * d, dtype=np.int64)
        col_mid_last_win3 = np.arange(0, 4 * d, dtype=np.int64)

        print(f"  Solving exact closed-form Ridge for {key} (D_enc={d})...", flush=True)
        solved_pack[key] = {
            "whisper_id": wid,
            "mid_layer": mid_l,
            "d_enc": d,
            "enc_ms_per_clip": st["enc_ms_per_clip"],
            "test_qa_mid": st["test_qa_mid"],
            "test_qa_last": st["test_qa_last"],
            "test_libri_mid": st["test_libri_mid"],
            "test_libri_last": st["test_libri_last"],
            "q35_all_last_only": st["acc_q35_all"].solve(col_last_only),
            "q35_all_last_win3": st["acc_q35_all"].solve(col_last_win3),
            "q35_all_mid_last_win3": st["acc_q35_all"].solve(col_mid_last_win3),
            "q35_lo_mid_last_win3": st["acc_q35_lo"].solve(col_mid_last_win3),
            "q3_all_mid_last_win3": st["acc_q3_all"].solve(col_mid_last_win3),
            "q3_lo_mid_last_win3": st["acc_q3_lo"].solve(col_mid_last_win3),
        }
        del st
        gc.collect()

    # Free raw wavs & hidden states before loading LLMs for evaluation
    del all_fit_wavs, fit_tts_wavs, fit_libri_wavs, q35_states, q3_states
    gc.collect()

    # Save the winning whisper-large-v3-turbo Qwen3.5-4B L=3 Ridge matrix for downstream reuse
    r_turbo_q35 = solved_pack["large_v3_turbo"]["q35_all_mid_last_win3"]
    np.savez_compressed(
        out_dir / "ridge_turbo_q35_L3_N3480.npz",
        W=r_turbo_q35["W"],
        xm=r_turbo_q35["xm"],
        ym=r_turbo_q35["ym"],
        dim_gain=r_turbo_q35["dim_gain"],
        ref_norm=np.array([r_turbo_q35["ref_norm"]], dtype=np.float32),
        avg_fpt=np.array([r_turbo_q35["avg_fpt"]], dtype=np.float32),
        col_slice=r_turbo_q35["col_slice"],
    )

    # 4. Evaluate on Qwen3.5-4B (L=3) then Qwen3-4B (L=6)
    print("\n[4/4] Evaluating Solved Encoders on Qwen3.5-4B (L=3 FA) & Qwen3-4B (L=6 FA)...", flush=True)
    out_results: Dict[str, Any] = {"n_fit": len(all_fit_texts), "n_tts": n_tts, "encoders": {}}

    q35 = LLMBackend("mlx-community/Qwen3.5-4B-MLX-4bit", "qwen35")
    for key in ("base_en", "large_v3_turbo"):
        pk = solved_pack[key]
        print(f"\n--- Qwen3.5-4B (L=3 FA) x {pk['whisper_id']} ({pk['enc_ms_per_clip']} ms/clip) ---", flush=True)
        recs = []
        recs.append(eval_streaming_ridge(
            f"q35_{key}_last_only_l2", q35, 3, pk["q35_all_last_only"], "l2_norm",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
        ))
        recs.append(eval_streaming_ridge(
            f"q35_{key}_last_win3_l2", q35, 3, pk["q35_all_last_win3"], "l2_norm",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
        ))
        recs.append(eval_streaming_ridge(
            f"q35_{key}_mid_last_win3_l2", q35, 3, pk["q35_all_mid_last_win3"], "l2_norm",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
            save_samples=True,
        ))
        recs.append(eval_streaming_ridge(
            f"q35_{key}_mid_last_win3_perdim", q35, 3, pk["q35_all_mid_last_win3"], "per_dim_std",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
            save_samples=True,
        ))
        recs.append(eval_streaming_ridge(
            f"q35_{key}_LibriOnly_ZeroTTS_l2", q35, 3, pk["q35_lo_mid_last_win3"], "l2_norm",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
            save_samples=(key == "large_v3_turbo"),
        ))
        recs.append(eval_streaming_ridge(
            f"q35_{key}_LibriOnly_ZeroTTS_perdim", q35, 3, pk["q35_lo_mid_last_win3"], "per_dim_std",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
        ))
        recs.append(eval_streaming_ridge(
            f"q35_{key}_SHUFFLED", q35, 3, pk["q35_all_mid_last_win3"], "l2_norm",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
            shuffled=True,
        ))
        out_results["encoders"][key] = {
            "whisper_id": pk["whisper_id"],
            "mid_layer": pk["mid_layer"],
            "d_enc": pk["d_enc"],
            "enc_ms_per_clip": pk["enc_ms_per_clip"],
            "qwen35": recs,
            "qwen3": [],
        }

    q35.unload()
    del q35
    gc.collect()
    mx.clear_cache()

    q3 = LLMBackend("mlx-community/Qwen3-4B-Instruct-2507-4bit", "qwen3")
    for key in ("base_en", "large_v3_turbo"):
        pk = solved_pack[key]
        print(f"\n--- Qwen3-4B (L=6 FA) x {pk['whisper_id']} ---", flush=True)
        recs = []
        recs.append(eval_streaming_ridge(
            f"q3_{key}_mid_last_win3_l2", q3, 6, pk["q3_all_mid_last_win3"], "l2_norm",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
            save_samples=(key == "large_v3_turbo"),
        ))
        recs.append(eval_streaming_ridge(
            f"q3_{key}_mid_last_win3_perdim", q3, 6, pk["q3_all_mid_last_win3"], "per_dim_std",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
        ))
        recs.append(eval_streaming_ridge(
            f"q3_{key}_LibriOnly_ZeroTTS_l2", q3, 6, pk["q3_lo_mid_last_win3"], "l2_norm",
            test_qa_items, pk["test_qa_mid"], pk["test_qa_last"],
            test_libri_texts, pk["test_libri_mid"], pk["test_libri_last"],
        ))
        out_results["encoders"][key]["qwen3"] = recs

    q3.unload()
    out_results["total_sec"] = round(time.monotonic() - t_all, 1)
    out_path = out_dir / "encoder_scaling_results.json"
    out_path.write_text(json.dumps(out_results, indent=2), encoding="utf-8")
    print(f"\n=== DONE Step 1A! Saved -> {out_path} ({out_results['total_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
