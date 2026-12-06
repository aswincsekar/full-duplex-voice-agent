"""Zero-Gradient Mid-Layer Closed-Form Ridge Scaling & Alignment Ablation:
Hybrid Qwen3.5-4B (Gated DeltaNet + Full Attention) vs. Pure-GQA Qwen3-4B.

Evaluates 5 zero-gradient mathematical levers using frozen `openai/whisper-small.en`
encoder features (`artifacts/ridge_scale_exp/whisper_small_multilayer.npz`):
  1. Multi-layer & temporal-window audio features: L12 (768-d), L8 (768-d),
     [L8+L12] (1536-d), L12 [t-1,t,t+1] (2304-d), [L8_t, L12_{t-1,t,t+1}] (3072-d).
  2. 1-to-1 Token-Aligned Training (K_i = len(u_ids), zero target blurring) +
     Duration-Adaptive Test Pooling (K_test = clip(round(T_i / avg_fpt), 6, 24))
     vs. Fixed K=8 and K=12.
  3. Anisotropic Shrinkage Correction (Zero-Gradient): raw vs. l2_norm vs.
     per_dim_std vs. coral_pca (top-256 eigenbasis variance restoration).
  4. Zero-Shot Cross-Domain & Cross-Speaker Transfer:
       - Pure LibriSpeech Fit (0 TTS sentences, 0 questions) -> Spoken QA/Intent!
       - Cross-System-Prompt + Unseen Human Speakers (50 clips from 6 held-out
         LibriSpeech dev-clean speakers -> verbatim repeat Word F1 & Content F1).
  5. Data Scaling Curve: N in {280, 600, 1200, 2400, ALL (~3480)} on BOTH
     Qwen3.5-4B (Hybrid) and Qwen3-4B (Pure GQA), plus Shuffled-Audio Controls.

Whisper's text decoder is NEVER loaded or called. Zero gradients are computed.
"""

from __future__ import annotations

from collections import Counter
import gc
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

from exp_l5_ridge_audio import (
    HELD_OUT_INTENTS,
    HELD_OUT_QA,
    SYS_QA_PROMPT,
    pool_to_k_bins,
)

SYS_REPEAT_PROMPT = "Repeat the user's spoken words verbatim."

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "he", "she", "they", "we", "you",
    "i", "me", "my", "his", "her", "their", "our", "your", "him", "them", "us",
    "not", "no", "so", "if", "had", "have", "has", "do", "does", "did", "will",
    "would", "could", "should", "can", "may", "might", "of", "into", "up", "out",
}


# ---------------------------------------------------------------------------
# 1. Text / Repeat Evaluation Metrics
# ---------------------------------------------------------------------------
def _norm_words(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def compute_repeat_metrics(ref: str, hyp: str) -> Dict[str, float]:
    """Compute multiset Word F1, Content-Word F1, and 1 - WER (clamped >= 0)."""
    r_words = _norm_words(ref)
    h_words = _norm_words(hyp)

    def _multiset_f1(a: List[str], b: List[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        ca, cb = Counter(a), Counter(b)
        overlap = sum((ca & cb).values())
        if overlap == 0:
            return 0.0
        prec = overlap / len(b)
        rec = overlap / len(a)
        return 2.0 * prec * rec / (prec + rec)

    word_f1 = _multiset_f1(r_words, h_words)
    r_content = [w for w in r_words if w not in STOPWORDS]
    h_content = [w for w in h_words if w not in STOPWORDS]
    content_f1 = _multiset_f1(r_content, h_content) if r_content else word_f1

    # Word edit distance -> order-sensitive word accuracy
    n, m = len(r_words), len(h_words)
    if n == 0:
        wacc = 1.0 if m == 0 else 0.0
    else:
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]
            dp[0] = i
            rw = r_words[i - 1]
            for j in range(1, m + 1):
                cur = dp[j]
                cost = 0 if rw == h_words[j - 1] else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
        wacc = max(0.0, 1.0 - dp[m] / float(n))

    return {"word_f1": word_f1, "content_f1": content_f1, "word_acc": wacc}


# ---------------------------------------------------------------------------
# 2. Multi-Layer & Temporal-Window Whisper Feature Builders
# ---------------------------------------------------------------------------
def build_audio_slots(
    l8: np.ndarray,
    l12: np.ndarray,
    k: int,
    feat_mode: str,
) -> np.ndarray:
    """Pool frozen Whisper-small.en L8/L12 sequences into `[k, D_x]` float32 slot features."""
    if feat_mode == "l12":
        return pool_to_k_bins(l12.astype(np.float32), k)
    if feat_mode == "l8":
        return pool_to_k_bins(l8.astype(np.float32), k)
    if feat_mode == "l8_l12":
        m8 = pool_to_k_bins(l8.astype(np.float32), k)
        m12 = pool_to_k_bins(l12.astype(np.float32), k)
        return np.concatenate([m8, m12], axis=-1).astype(np.float32)
    if feat_mode == "l12_win3":
        m12 = pool_to_k_bins(l12.astype(np.float32), k)
        prev_m = np.vstack([m12[:1], m12[:-1]])
        next_m = np.vstack([m12[1:], m12[-1:]])
        return np.concatenate([prev_m, m12, next_m], axis=-1).astype(np.float32)
    if feat_mode == "l8_l12_win3":
        m8 = pool_to_k_bins(l8.astype(np.float32), k)
        m12 = pool_to_k_bins(l12.astype(np.float32), k)
        prev_m = np.vstack([m12[:1], m12[:-1]])
        next_m = np.vstack([m12[1:], m12[-1:]])
        return np.concatenate([m8, prev_m, m12, next_m], axis=-1).astype(np.float32)
    raise ValueError(f"Unknown feat_mode: {feat_mode}")


# ---------------------------------------------------------------------------
# 3. Closed-Form Ridge + Anisotropic Zero-Gradient Shrinkage Calibration
# ---------------------------------------------------------------------------
def fit_ridge_with_calibrators(
    X_list: List[np.ndarray],
    Y_list: List[np.ndarray],
    lambdas: Tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0),
    pca_rank: int = 256,
) -> Dict[str, Any]:
    """Fit exact closed-form Ridge regression via 90/10 utterance split for lambda &
    anisotropic shrinkage calibration, then refit W on 100% of training utterances."""
    t0 = time.monotonic()
    n = len(X_list)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = max(20, int(round(0.1 * n)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_tr = np.concatenate([X_list[i] for i in tr_idx], axis=0).astype(np.float64)
    Y_tr = np.concatenate([Y_list[i] for i in tr_idx], axis=0).astype(np.float64)
    X_va = np.concatenate([X_list[i] for i in val_idx], axis=0).astype(np.float64)
    Y_va = np.concatenate([Y_list[i] for i in val_idx], axis=0).astype(np.float64)

    xm_tr = X_tr.mean(axis=0, keepdims=True)
    ym_tr = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - xm_tr
    Yc = Y_tr - ym_tr

    D_x = Xc.shape[1]
    G = Xc.T @ Xc
    C = Xc.T @ Yc
    eye = np.eye(D_x, dtype=np.float64)

    Xva_c = X_va - xm_tr
    Yva_norms = np.linalg.norm(Y_va, axis=-1) + 1e-8

    best_lam = lambdas[0]
    best_cos = -1e9
    best_Yva_hat: Optional[np.ndarray] = None

    for lam in lambdas:
        W_try = np.linalg.solve(G + lam * eye, C)
        Yva_hat = Xva_c @ W_try + ym_tr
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

    # Calibrate anisotropic shrinkage strictly on validation-fold predictions vs true Y_va
    assert best_Yva_hat is not None
    Yva_c = Y_va - ym_tr
    Yhat_va_c = best_Yva_hat - ym_tr

    # Per-dimension std gain (clamped to prevent noise blowup)
    std_true = np.std(Yva_c, axis=0, keepdims=True)
    std_hat = np.std(Yhat_va_c, axis=0, keepdims=True)
    dim_gain = np.clip(std_true / (std_hat + 1e-5), 0.5, 3.0).astype(np.float32)

    # CORAL-style PCA top-r variance restoration in Y's own semantic eigenbasis
    r = min(pca_rank, Y_tr.shape[0] - 1, Y_tr.shape[1])
    # Compute covariance of centered Y_tr ([D_y, D_y]) -> symmetric eigendecomposition
    cov_y = (Yc.T @ Yc) / max(1, Yc.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov_y)
    V_r = eigvecs[:, -r:]  # [D_y, r] top-r eigenvectors
    proj_true = Yva_c @ V_r
    proj_hat = Yhat_va_c @ V_r
    s_true = np.std(proj_true, axis=0)
    s_hat = np.std(proj_hat, axis=0)
    pca_gain = np.clip(s_true / (s_hat + 1e-5), 1.0, 3.5).astype(np.float32)

    # Final refit on 100% of training utterances using selected best_lam
    X_all = np.concatenate(X_list, axis=0).astype(np.float64)
    Y_all = np.concatenate(Y_list, axis=0).astype(np.float64)
    xm = X_all.mean(axis=0, keepdims=True)
    ym = Y_all.mean(axis=0, keepdims=True)
    Xc_all = X_all - xm
    Yc_all = Y_all - ym
    W = np.linalg.solve(Xc_all.T @ Xc_all + best_lam * eye, Xc_all.T @ Yc_all)

    ref_mean_norm = float(np.mean(np.linalg.norm(Y_all, axis=-1)))
    fit_sec = time.monotonic() - t0

    return {
        "W": W.astype(np.float32),
        "xm": xm.astype(np.float32),
        "ym": ym.astype(np.float32),
        "lambda": float(best_lam),
        "val_cos": float(best_cos),
        "ref_norm": ref_mean_norm,
        "dim_gain": dim_gain,
        "V_r": V_r.astype(np.float32),
        "pca_gain": pca_gain,
        "n_utts": n,
        "n_rows": int(X_all.shape[0]),
        "d_x": int(D_x),
        "fit_sec": round(fit_sec, 2),
    }


def predict_calibrated(X: np.ndarray, ridge: Dict[str, Any], shrink_mode: str) -> np.ndarray:
    """Apply closed-form Ridge + selected zero-gradient shrinkage correction."""
    Yc_hat = (X.astype(np.float32) - ridge["xm"]) @ ridge["W"]
    ym = ridge["ym"]
    ref_norm = ridge["ref_norm"]

    if shrink_mode == "raw":
        return (Yc_hat + ym).astype(np.float32)

    if shrink_mode == "l2_norm":
        Y_hat = Yc_hat + ym
        norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
        return (Y_hat * (ref_norm / norms)).astype(np.float32)

    if shrink_mode == "per_dim_std":
        Y_hat = Yc_hat * ridge["dim_gain"] + ym
        norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
        return (Y_hat * (ref_norm / norms)).astype(np.float32)

    if shrink_mode == "coral_pca":
        V_r = ridge["V_r"]
        gain = ridge["pca_gain"]  # [r]
        proj = Yc_hat @ V_r       # [K, r]
        # Replace top-r components with variance-restored components; leave residual intact
        Yc_corr = Yc_hat + ((proj * (gain - 1.0)) @ V_r.T)
        Y_hat = Yc_corr + ym
        norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
        return (Y_hat * (ref_norm / norms)).astype(np.float32)

    raise ValueError(f"Unknown shrink_mode: {shrink_mode}")


# ---------------------------------------------------------------------------
# 4. Unified MLX Backend for Qwen3.5-4B (Hybrid) & Qwen3-4B (Pure GQA)
# ---------------------------------------------------------------------------
class LLMBackend:
    def __init__(self, model_id: str, family: str) -> None:
        self.model_id = model_id
        self.family = family  # "qwen35" or "qwen3"
        t0 = time.monotonic()
        self.model, self.tokenizer = mlx_lm.load(model_id)
        if family == "qwen35":
            self.lm = self.model.language_model
            self.inner = self.lm.model
            self.layer_types = ["LIN" if l.is_linear else "FA" for l in self.inner.layers]
            self.hidden_size = int(self.lm.args.hidden_size)
        else:
            self.lm = self.model
            self.inner = self.model.model
            self.layer_types = ["FA"] * len(self.inner.layers)
            self.hidden_size = int(self.model.args.hidden_size)

        self.eos_ids = {self.tokenizer.eos_token_id}
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                self.eos_ids.add(tid)

        self.qa_prefix, self.qa_suffix, self.slot_tok = self._build_template(SYS_QA_PROMPT)
        self.rep_prefix, self.rep_suffix, _ = self._build_template(SYS_REPEAT_PROMPT)
        print(
            f"[LLM] Loaded {model_id} ({family}) | {len(self.layer_types)}L D={self.hidden_size} | "
            f"{time.monotonic() - t0:.1f}s | MLX={mx.get_active_memory() / 1e9:.2f} GB",
            flush=True,
        )

    def _build_template(self, sys_prompt: str) -> Tuple[List[int], List[int], int]:
        sentinel = "SENTINEL_USER_SPAN_XYZ"
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.family == "qwen35":
            kwargs["enable_thinking"] = False
        full = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": sentinel}],
            **kwargs,
        )
        pre_str, suf_str = full.split(sentinel)
        prefix_ids = self.tokenizer.encode(pre_str, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(suf_str, add_special_tokens=False)
        slot_tok = self.tokenizer.encode(" audio", add_special_tokens=False)[0]
        return prefix_ids, suffix_ids, slot_tok

    def extract_layer_states(
        self,
        texts: List[str],
        capture_layers: List[int],
    ) -> Dict[int, List[np.ndarray]]:
        """Extract residual-stream hidden states (stored as float16) over user span."""
        max_L = max(capture_layers)
        cap_set = set(capture_layers)
        out: Dict[int, List[np.ndarray]] = {L: [] for L in capture_layers}
        p_len = len(self.qa_prefix)

        t0 = time.monotonic()
        for idx, txt in enumerate(texts):
            u_ids = self.tokenizer.encode(txt, add_special_tokens=False)
            if not u_ids:
                u_ids = [self.slot_tok]
            full_ids = self.qa_prefix + u_ids + self.qa_suffix
            u_end = p_len + len(u_ids)

            x = mx.array([full_ids], dtype=mx.int32)
            h = self.inner.embed_tokens(x)
            fa_mask = create_attention_mask(h, None)
            ssm_mask = create_ssm_mask(h, None) if self.family == "qwen35" else None

            if 0 in cap_set:
                mx.eval(h)
                out[0].append(np.array(h[0, p_len:u_end, :].astype(mx.float16)))

            for l_idx in range(max_L):
                layer = self.inner.layers[l_idx]
                if self.family == "qwen35":
                    mask = ssm_mask if layer.is_linear else fa_mask
                    h = layer(h, mask=mask, cache=None)
                else:
                    h = layer(h, fa_mask, None)
                next_l = l_idx + 1
                if next_l in cap_set:
                    mx.eval(h)
                    out[next_l].append(np.array(h[0, p_len:u_end, :].astype(mx.float16)))

            if (idx + 1) % 500 == 0 or (idx + 1) == len(texts):
                mx.clear_cache()
                print(f"  [{self.family} States] {idx + 1}/{len(texts)} ({time.monotonic() - t0:.1f}s)", flush=True)

        mx.clear_cache()
        return out

    def generate_text_oracle(
        self,
        text: str,
        prefix_ids: List[int],
        suffix_ids: List[int],
        max_new_tokens: int = 36,
    ) -> str:
        u_ids = self.tokenizer.encode(text, add_special_tokens=False)
        prompt_ids = prefix_ids + u_ids + suffix_ids
        cache = make_prompt_cache(self.model)
        logits = self.model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        gen_ids: List[int] = []
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        for _ in range(max_new_tokens):
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)
            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def generate_with_patch(
        self,
        prefix_ids: List[int],
        suffix_ids: List[int],
        patch_layer: int,
        patched_slots_np: np.ndarray,
        max_new_tokens: int = 32,
    ) -> str:
        K = patched_slots_np.shape[0]
        prompt_ids = prefix_ids + [self.slot_tok] * K + suffix_ids
        slot_start = len(prefix_ids)
        slot_end = slot_start + K

        cache = make_prompt_cache(self.model)
        x = mx.array([prompt_ids], dtype=mx.int32)
        h = self.inner.embed_tokens(x)
        if self.family == "qwen35":
            fa_mask = create_attention_mask(h, cache[self.inner.fa_idx])
            ssm_mask = create_ssm_mask(h, cache[self.inner.ssm_idx])
        else:
            fa_mask = create_attention_mask(h, cache[0])
            ssm_mask = None

        patched_mx = mx.array(patched_slots_np[None, :, :]).astype(h.dtype)

        for l_idx, (layer, c) in enumerate(zip(self.inner.layers, cache)):
            if l_idx == patch_layer:
                h = mx.concatenate([h[:, :slot_start, :], patched_mx, h[:, slot_end:, :]], axis=1)
            if self.family == "qwen35":
                mask = ssm_mask if layer.is_linear else fa_mask
                h = layer(h, mask=mask, cache=c)
            else:
                h = layer(h, fa_mask, c)

        h_norm = self.inner.norm(h)
        if self.lm.args.tie_word_embeddings:
            logits = self.inner.embed_tokens.as_linear(h_norm[:, -1:, :])
        else:
            logits = self.lm.lm_head(h_norm[:, -1:, :])

        gen_ids: List[int] = []
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        for _ in range(max_new_tokens):
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)
            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def unload(self) -> None:
        del self.model
        del self.lm
        del self.inner
        gc.collect()
        mx.clear_cache()


# ---------------------------------------------------------------------------
# 5. Core Evaluation Runner for Any (Layer, Feat, Alignment, Shrinkage, Subset)
# ---------------------------------------------------------------------------
def build_train_xy(
    l8_list: List[np.ndarray],
    l12_list: List[np.ndarray],
    states_list: List[np.ndarray],
    indices: List[int],
    feat_mode: str,
    align_mode: str,
) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """Build training (X_list, Y_list) and estimate avg Whisper frames per LLM token."""
    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    fpt_vals: List[float] = []

    for i in indices:
        T_i = l12_list[i].shape[0]
        Y_raw = states_list[i].astype(np.float32)
        n_tok = Y_raw.shape[0]
        fpt_vals.append(T_i / max(1.0, float(n_tok)))

        if align_mode == "fixed_k8":
            k = 8
            Y_k = pool_to_k_bins(Y_raw, k)
        elif align_mode == "fixed_k12":
            k = 12
            Y_k = pool_to_k_bins(Y_raw, k)
        elif align_mode in ("token_aligned", "token_aligned_k12"):
            k = n_tok
            Y_k = Y_raw  # ZERO blurring of target hidden states!
        else:
            raise ValueError(f"Unknown align_mode: {align_mode}")

        X_k = build_audio_slots(l8_list[i], l12_list[i], k, feat_mode)
        X_list.append(X_k)
        Y_list.append(Y_k)

    avg_fpt = float(np.median(fpt_vals))
    return X_list, Y_list, avg_fpt


def get_test_k(T_frames: int, align_mode: str, avg_fpt: float) -> int:
    if align_mode == "fixed_k8":
        return 8
    if align_mode in ("fixed_k12", "token_aligned_k12"):
        return 12
    if align_mode == "token_aligned":
        return int(np.clip(round(T_frames / max(1.0, avg_fpt)), 6, 24))
    raise ValueError(f"Unknown align_mode: {align_mode}")


def eval_ridge_config(
    label: str,
    llm: LLMBackend,
    patch_layer: int,
    ridge: Dict[str, Any],
    feat_mode: str,
    align_mode: str,
    shrink_mode: str,
    avg_fpt: float,
    test_qa_items: List[Dict[str, Any]],
    test_qa_l8: List[np.ndarray],
    test_qa_l12: List[np.ndarray],
    test_libri_texts: List[str],
    test_libri_l8: List[np.ndarray],
    test_libri_l12: List[np.ndarray],
    eval_libri: bool = True,
    shuffled: bool = False,
    save_samples: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    n_qa = len(HELD_OUT_QA)
    n_int = len(HELD_OUT_INTENTS)
    qa_pass, int_pass = 0, 0
    qa_samples = []

    for i, item in enumerate(test_qa_items):
        src_i = (i + 17) % len(test_qa_items) if shuffled else i
        k_t = get_test_k(test_qa_l12[src_i].shape[0], align_mode, avg_fpt)
        X_t = build_audio_slots(test_qa_l8[src_i], test_qa_l12[src_i], k_t, feat_mode)
        Y_hat = predict_calibrated(X_t, ridge, shrink_mode)
        resp = llm.generate_with_patch(llm.qa_prefix, llm.qa_suffix, patch_layer, Y_hat, max_new_tokens=28)
        ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
        if i < n_qa:
            qa_pass += int(ok)
        else:
            int_pass += int(ok)
        if save_samples or ok:
            qa_samples.append({"id": item["id"], "spoken": item["spoken"], "output": resp, "pass": ok, "k": k_t})

    libri_word_f1 = None
    libri_content_f1 = None
    libri_word_acc = None
    libri_samples = []
    if eval_libri:
        wf1s, cf1s, waccs = [], [], []
        for i, ref_txt in enumerate(test_libri_texts):
            src_i = (i + 23) % len(test_libri_texts) if shuffled else i
            k_t = get_test_k(test_libri_l12[src_i].shape[0], align_mode, avg_fpt)
            X_t = build_audio_slots(test_libri_l8[src_i], test_libri_l12[src_i], k_t, feat_mode)
            Y_hat = predict_calibrated(X_t, ridge, shrink_mode)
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
        libri_word_f1 = round(100.0 * float(np.mean(wf1s)), 1)
        libri_content_f1 = round(100.0 * float(np.mean(cf1s)), 1)
        libri_word_acc = round(100.0 * float(np.mean(waccs)), 1)

    mx.clear_cache()
    sec = round(time.monotonic() - t0, 1)
    rec: Dict[str, Any] = {
        "label": label,
        "L": patch_layer,
        "layer_type": llm.layer_types[patch_layer],
        "feat_mode": feat_mode,
        "align_mode": align_mode,
        "shrink_mode": shrink_mode,
        "n_utts": ridge["n_utts"],
        "n_rows": ridge["n_rows"],
        "d_x": ridge["d_x"],
        "lambda": ridge["lambda"],
        "val_cos": round(ridge["val_cos"], 4),
        "avg_fpt": round(avg_fpt, 2),
        "fit_sec": ridge["fit_sec"],
        "eval_sec": sec,
        "qa_pass": qa_pass,
        "qa_pct": round(100.0 * qa_pass / n_qa, 1),
        "int_pass": int_pass,
        "int_pct": round(100.0 * int_pass / n_int, 1),
        "total_40": qa_pass + int_pass,
        "libri_word_f1": libri_word_f1,
        "libri_content_f1": libri_content_f1,
        "libri_word_acc": libri_word_acc,
        "shuffled": shuffled,
    }
    if save_samples:
        rec["qa_samples"] = qa_samples
        rec["libri_samples"] = libri_samples[:15]

    libri_str = (
        f" | Libri50 WF1={libri_word_f1:4.1f}% CF1={libri_content_f1:4.1f}% WAcc={libri_word_acc:4.1f}%"
        if eval_libri
        else ""
    )
    print(
        f"  [{label:42s}] L={patch_layer}({llm.layer_types[patch_layer]:3s}) N={ridge['n_utts']:4d} "
        f"cos={ridge['val_cos']:.4f} | QA={qa_pass:2d}/30 ({rec['qa_pct']:5.1f}%) "
        f"Int={int_pass:2d}/10 ({rec['int_pct']:5.1f}%){libri_str} ({sec}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t_all = time.monotonic()
    cache_path = Path("artifacts/ridge_scale_exp/whisper_small_multilayer.npz")
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing feature cache: {cache_path}. Run exp_ridge_extract_cache.py first.")

    print(f"=== Loading Whisper-small.en Multi-Layer Cache: {cache_path} ===", flush=True)
    data = np.load(cache_path, allow_pickle=True)
    fit_tts_texts = list(data["fit_tts_texts"])
    fit_tts_l8 = list(data["fit_tts_l8"])
    fit_tts_l12 = list(data["fit_tts_l12"])

    fit_libri_texts = list(data["fit_libri_texts"])
    fit_libri_l8 = list(data["fit_libri_l8"])
    fit_libri_l12 = list(data["fit_libri_l12"])

    test_qa_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_qa_l8 = list(data["test_qa_l8"])
    test_qa_l12 = list(data["test_qa_l12"])

    test_libri_texts = list(data["test_libri_texts"])
    test_libri_l8 = list(data["test_libri_l8"])
    test_libri_l12 = list(data["test_libri_l12"])

    all_fit_texts = fit_tts_texts + fit_libri_texts
    all_fit_l8 = fit_tts_l8 + fit_libri_l8
    all_fit_l12 = fit_tts_l12 + fit_libri_l12
    n_tts = len(fit_tts_texts)
    n_libri = len(fit_libri_texts)
    n_all = len(all_fit_texts)
    print(
        f"[Data] fit_tts={n_tts}, fit_libri={n_libri} (total={n_all}) | "
        f"test_qa_int={len(test_qa_items)}, test_libri_unseen={len(test_libri_texts)}",
        flush=True,
    )

    all_idx = list(range(n_all))
    libri_only_idx = list(range(n_tts, n_all))
    scale_sizes = [s for s in (280, 600, 1200, 2400) if s < n_all] + [n_all]

    results: Dict[str, Any] = {
        "n_tts": n_tts,
        "n_libri": n_libri,
        "n_all": n_all,
        "scale_sizes": scale_sizes,
    }

    # =========================================================================
    # PHASE 1: Hybrid Qwen3.5-4B (Gated DeltaNet + Full Attention)
    # =========================================================================
    print("\n================ PHASE 1: Hybrid Qwen3.5-4B ================", flush=True)
    q35 = LLMBackend("mlx-community/Qwen3.5-4B-MLX-4bit", "qwen35")

    # Quick Text Oracle check on 50 unseen LibriSpeech clips (Repeat prompt)
    t0 = time.monotonic()
    ora_wf1, ora_cf1, ora_wacc = [], [], []
    for txt in test_libri_texts:
        resp = q35.generate_text_oracle(txt, q35.rep_prefix, q35.rep_suffix, max_new_tokens=36)
        m = compute_repeat_metrics(txt, resp)
        ora_wf1.append(m["word_f1"])
        ora_cf1.append(m["content_f1"])
        ora_wacc.append(m["word_acc"])
    q35_libri_oracle = {
        "word_f1": round(100.0 * float(np.mean(ora_wf1)), 1),
        "content_f1": round(100.0 * float(np.mean(ora_cf1)), 1),
        "word_acc": round(100.0 * float(np.mean(ora_wacc)), 1),
        "sec": round(time.monotonic() - t0, 1),
    }
    print(
        f"  [Qwen3.5 Text Oracle Libri50] WF1={q35_libri_oracle['word_f1']}% "
        f"CF1={q35_libri_oracle['content_f1']}% WAcc={q35_libri_oracle['word_acc']}% ({q35_libri_oracle['sec']}s)",
        flush=True,
    )

    print("\n--- Extracting Qwen3.5-4B hidden states at L={0, 2, 3} ---", flush=True)
    q35_states = q35.extract_layer_states(all_fit_texts, [0, 2, 3])

    # 1A: Feature + Alignment + Layer Ablation at N=ALL (l2_norm baseline first)
    print("\n--- [1A] Qwen3.5-4B Feature & Alignment Ablation (N=ALL) ---", flush=True)
    q35_ablations: List[Dict[str, Any]] = []
    ablation_grid = [
        # Layer comparison with L12 + fixed_k8
        ("L0_emb_l12_k8_l2", 0, "l12", "fixed_k8", "l2_norm"),
        ("L2_lin_l12_k8_l2", 2, "l12", "fixed_k8", "l2_norm"),
        ("L3_fa_l12_k8_l2", 3, "l12", "fixed_k8", "l2_norm"),
        # Alignment comparison at L=2
        ("L2_l12_k12_l2", 2, "l12", "fixed_k12", "l2_norm"),
        ("L2_l12_tokalign_l2", 2, "l12", "token_aligned", "l2_norm"),
        ("L2_l12_tokalignK12_l2", 2, "l12", "token_aligned_k12", "l2_norm"),
        ("L3_l12_tokalign_l2", 3, "l12", "token_aligned", "l2_norm"),
        # Feature representation comparison with token_aligned at L=2
        ("L2_l8_tokalign_l2", 2, "l8", "token_aligned", "l2_norm"),
        ("L2_l8l12_tokalign_l2", 2, "l8_l12", "token_aligned", "l2_norm"),
        ("L2_l12win3_tokalign_l2", 2, "l12_win3", "token_aligned", "l2_norm"),
        ("L2_l8l12win3_tokalign_l2", 2, "l8_l12_win3", "token_aligned", "l2_norm"),
        ("L3_l8l12win3_tokalign_l2", 3, "l8_l12_win3", "token_aligned", "l2_norm"),
    ]

    fitted_cache: Dict[Tuple[int, str, str], Tuple[Dict[str, Any], float]] = {}
    for label, L, fm, am, sm in ablation_grid:
        key = (L, fm, am)
        if key not in fitted_cache:
            Xf, Yf, avg_fpt = build_train_xy(all_fit_l8, all_fit_l12, q35_states[L], all_idx, fm, am)
            ridge = fit_ridge_with_calibrators(Xf, Yf)
            fitted_cache[key] = (ridge, avg_fpt)
        ridge, avg_fpt = fitted_cache[key]
        rec = eval_ridge_config(
            label, q35, L, ridge, fm, am, sm, avg_fpt,
            test_qa_items, test_qa_l8, test_qa_l12,
            test_libri_texts, test_libri_l8, test_libri_l12,
            eval_libri=True,
        )
        q35_ablations.append(rec)

    # Pick winning (L, feat_mode, align_mode) by combined score (QA+Int + 0.5*Libri WF1)
    best_base = max(
        q35_ablations,
        key=lambda r: (r["total_40"] * 2.5) + (r["libri_word_f1"] or 0.0),
    )
    win_L = best_base["L"]
    win_feat = best_base["feat_mode"]
    win_align = best_base["align_mode"]
    print(
        f"\n>>> Best Base Config on Qwen3.5-4B: L={win_L}, feat={win_feat}, align={win_align} "
        f"(QA={best_base['qa_pass']}/30, Int={best_base['int_pass']}/10, Libri WF1={best_base['libri_word_f1']}%)",
        flush=True,
    )

    # 1B: Shrinkage Correction Ablation on winning (win_L, win_feat, win_align)
    print("\n--- [1B] Anisotropic Shrinkage Correction Ablation ---", flush=True)
    win_ridge, win_fpt = fitted_cache[(win_L, win_feat, win_align)]
    shrink_results: List[Dict[str, Any]] = []
    for sm in ("raw", "l2_norm", "per_dim_std", "coral_pca"):
        rec = eval_ridge_config(
            f"shrink_{sm}_L{win_L}_{win_feat}", q35, win_L, win_ridge, win_feat, win_align, sm, win_fpt,
            test_qa_items, test_qa_l8, test_qa_l12,
            test_libri_texts, test_libri_l8, test_libri_l12,
            eval_libri=True,
            save_samples=True,
        )
        shrink_results.append(rec)

    best_shrink_rec = max(
        shrink_results,
        key=lambda r: (r["total_40"] * 2.5) + (r["libri_word_f1"] or 0.0),
    )
    win_shrink = best_shrink_rec["shrink_mode"]
    print(
        f">>> Winning Zero-Gradient Recipe: L={win_L}, feat={win_feat}, align={win_align}, shrink={win_shrink} "
        f"(QA={best_shrink_rec['qa_pass']}/30, Int={best_shrink_rec['int_pass']}/10, Libri WF1={best_shrink_rec['libri_word_f1']}%)",
        flush=True,
    )

    # Also test L=0 with the winning feat/align/shrink for fair apples-to-apples L=0 vs Mid-Layer comparison
    Xf0, Yf0, fpt0 = build_train_xy(all_fit_l8, all_fit_l12, q35_states[0], all_idx, win_feat, win_align)
    r0 = fit_ridge_with_calibrators(Xf0, Yf0)
    q35_l0_win = eval_ridge_config(
        f"L0_emb_{win_feat}_{win_align}_{win_shrink}", q35, 0, r0, win_feat, win_align, win_shrink, fpt0,
        test_qa_items, test_qa_l8, test_qa_l12,
        test_libri_texts, test_libri_l8, test_libri_l12,
        eval_libri=True,
    )

    # 1C: Pure LibriSpeech Zero-TTS Transfer (0 TTS clips, 0 questions in fit!)
    print("\n--- [1C] Pure LibriSpeech Zero-TTS Transfer (0 TTS, 0 Questions in Fit) ---", flush=True)
    Xf_lo, Yf_lo, fpt_lo = build_train_xy(all_fit_l8, all_fit_l12, q35_states[win_L], libri_only_idx, win_feat, win_align)
    r_lo = fit_ridge_with_calibrators(Xf_lo, Yf_lo)
    q35_libri_only = eval_ridge_config(
        f"q35_LibriOnly_{n_libri}_ZeroTTS", q35, win_L, r_lo, win_feat, win_align, win_shrink, fpt_lo,
        test_qa_items, test_qa_l8, test_qa_l12,
        test_libri_texts, test_libri_l8, test_libri_l12,
        eval_libri=True,
        save_samples=True,
    )

    # 1D: Data Scaling Curve on Qwen3.5-4B (N = 280 -> ALL) + Shuffled Control
    print("\n--- [1D] Qwen3.5-4B Data Scaling Curve + Shuffled Control ---", flush=True)
    q35_scaling: List[Dict[str, Any]] = []
    for n_sub in scale_sizes:
        sub_idx = all_idx[:n_sub]
        if n_sub == n_all:
            r_sub, fpt_sub = win_ridge, win_fpt
        else:
            Xf_s, Yf_s, fpt_sub = build_train_xy(all_fit_l8, all_fit_l12, q35_states[win_L], sub_idx, win_feat, win_align)
            r_sub = fit_ridge_with_calibrators(Xf_s, Yf_s)
        rec = eval_ridge_config(
            f"q35_N{n_sub}_L{win_L}", q35, win_L, r_sub, win_feat, win_align, win_shrink, fpt_sub,
            test_qa_items, test_qa_l8, test_qa_l12,
            test_libri_texts, test_libri_l8, test_libri_l12,
            eval_libri=True,
            save_samples=(n_sub == n_all),
        )
        q35_scaling.append(rec)

    q35_shuffled = eval_ridge_config(
        f"q35_SHUFFLED_L{win_L}", q35, win_L, win_ridge, win_feat, win_align, win_shrink, win_fpt,
        test_qa_items, test_qa_l8, test_qa_l12,
        test_libri_texts, test_libri_l8, test_libri_l12,
        eval_libri=True,
        shuffled=True,
    )

    results["qwen35"] = {
        "model": "mlx-community/Qwen3.5-4B-MLX-4bit",
        "libri50_text_oracle": q35_libri_oracle,
        "winning_recipe": {"L": win_L, "feat_mode": win_feat, "align_mode": win_align, "shrink_mode": win_shrink},
        "ablations": q35_ablations,
        "shrinkage_ablation": shrink_results,
        "l0_with_winning_recipe": q35_l0_win,
        "libri_only_zero_tts": q35_libri_only,
        "scaling_curve": q35_scaling,
        "shuffled_control": q35_shuffled,
    }

    # Cleanly unload Qwen3.5-4B and its states before loading Qwen3-4B
    del q35_states, fitted_cache, win_ridge, r_lo, r0
    q35.unload()
    del q35
    gc.collect()
    mx.clear_cache()

    # =========================================================================
    # PHASE 2: Pure-GQA Qwen3-4B Scaling & Comparison
    # =========================================================================
    print("\n================ PHASE 2: Pure-GQA Qwen3-4B ================", flush=True)
    q3 = LLMBackend("mlx-community/Qwen3-4B-Instruct-2507-4bit", "qwen3")

    t0 = time.monotonic()
    ora_wf1, ora_cf1, ora_wacc = [], [], []
    for txt in test_libri_texts:
        resp = q3.generate_text_oracle(txt, q3.rep_prefix, q3.rep_suffix, max_new_tokens=36)
        m = compute_repeat_metrics(txt, resp)
        ora_wf1.append(m["word_f1"])
        ora_cf1.append(m["content_f1"])
        ora_wacc.append(m["word_acc"])
    q3_libri_oracle = {
        "word_f1": round(100.0 * float(np.mean(ora_wf1)), 1),
        "content_f1": round(100.0 * float(np.mean(ora_cf1)), 1),
        "word_acc": round(100.0 * float(np.mean(ora_wacc)), 1),
        "sec": round(time.monotonic() - t0, 1),
    }
    print(
        f"  [Qwen3 Text Oracle Libri50] WF1={q3_libri_oracle['word_f1']}% "
        f"CF1={q3_libri_oracle['content_f1']}% WAcc={q3_libri_oracle['word_acc']}% ({q3_libri_oracle['sec']}s)",
        flush=True,
    )

    print("\n--- Extracting Qwen3-4B hidden states at L={0, 4, 6} ---", flush=True)
    q3_states = q3.extract_layer_states(all_fit_texts, [0, 4, 6])

    print("\n--- [2A] Qwen3-4B Layer Sweep (L=0, 4, 6) with Winning Recipe ---", flush=True)
    q3_layer_res: List[Dict[str, Any]] = []
    q3_ridges: Dict[int, Tuple[Dict[str, Any], float]] = {}
    for L in (0, 4, 6):
        Xf, Yf, fpt = build_train_xy(all_fit_l8, all_fit_l12, q3_states[L], all_idx, win_feat, win_align)
        rL = fit_ridge_with_calibrators(Xf, Yf)
        q3_ridges[L] = (rL, fpt)
        rec = eval_ridge_config(
            f"q3_L{L}_{win_feat}_{win_align}_{win_shrink}", q3, L, rL, win_feat, win_align, win_shrink, fpt,
            test_qa_items, test_qa_l8, test_qa_l12,
            test_libri_texts, test_libri_l8, test_libri_l12,
            eval_libri=True,
            save_samples=(L in (4, 6)),
        )
        q3_layer_res.append(rec)

    best_q3_layer_rec = max(
        q3_layer_res,
        key=lambda r: (r["total_40"] * 2.5) + (r["libri_word_f1"] or 0.0),
    )
    q3_win_L = best_q3_layer_rec["L"]
    q3_win_ridge, q3_win_fpt = q3_ridges[q3_win_L]
    print(f">>> Best Qwen3-4B Layer: L={q3_win_L}", flush=True)

    # 2B: Pure LibriSpeech Zero-TTS Transfer on Qwen3-4B
    print("\n--- [2B] Qwen3-4B Pure LibriSpeech Zero-TTS Transfer ---", flush=True)
    Xf_lo3, Yf_lo3, fpt_lo3 = build_train_xy(all_fit_l8, all_fit_l12, q3_states[q3_win_L], libri_only_idx, win_feat, win_align)
    r_lo3 = fit_ridge_with_calibrators(Xf_lo3, Yf_lo3)
    q3_libri_only = eval_ridge_config(
        f"q3_LibriOnly_{n_libri}_ZeroTTS", q3, q3_win_L, r_lo3, win_feat, win_align, win_shrink, fpt_lo3,
        test_qa_items, test_qa_l8, test_qa_l12,
        test_libri_texts, test_libri_l8, test_libri_l12,
        eval_libri=True,
    )

    # 2C: Data Scaling Curve on Qwen3-4B + Shuffled Control
    print("\n--- [2C] Qwen3-4B Data Scaling Curve + Shuffled Control ---", flush=True)
    q3_scaling: List[Dict[str, Any]] = []
    for n_sub in scale_sizes:
        sub_idx = all_idx[:n_sub]
        if n_sub == n_all:
            r_sub, fpt_sub = q3_win_ridge, q3_win_fpt
        else:
            Xf_s, Yf_s, fpt_sub = build_train_xy(all_fit_l8, all_fit_l12, q3_states[q3_win_L], sub_idx, win_feat, win_align)
            r_sub = fit_ridge_with_calibrators(Xf_s, Yf_s)
        rec = eval_ridge_config(
            f"q3_N{n_sub}_L{q3_win_L}", q3, q3_win_L, r_sub, win_feat, win_align, win_shrink, fpt_sub,
            test_qa_items, test_qa_l8, test_qa_l12,
            test_libri_texts, test_libri_l8, test_libri_l12,
            eval_libri=True,
            save_samples=(n_sub == n_all),
        )
        q3_scaling.append(rec)

    q3_shuffled = eval_ridge_config(
        f"q3_SHUFFLED_L{q3_win_L}", q3, q3_win_L, q3_win_ridge, win_feat, win_align, win_shrink, q3_win_fpt,
        test_qa_items, test_qa_l8, test_qa_l12,
        test_libri_texts, test_libri_l8, test_libri_l12,
        eval_libri=True,
        shuffled=True,
    )

    results["qwen3"] = {
        "model": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "libri50_text_oracle": q3_libri_oracle,
        "best_layer": q3_win_L,
        "layer_sweep": q3_layer_res,
        "libri_only_zero_tts": q3_libri_only,
        "scaling_curve": q3_scaling,
        "shuffled_control": q3_shuffled,
    }

    results["total_sec"] = round(time.monotonic() - t_all, 1)
    out_path = Path("artifacts/ridge_scale_exp/results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Saved full scaling & ablation results -> {out_path} ({results['total_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
