"""Experiment #2: Cross-Size & Cross-Family Generalization of Zero-Gradient Mid-Layer Ridge
using cached frozen `openai/whisper-large-v3-turbo` (L32, 1280-d, N = 3,480).

Tests TWO additional frozen 4-bit LLMs to prove generality across scale & architecture family:
  1. `mlx-community/Qwen3.5-2B-MLX-4bit` (smaller Hybrid [LIN, LIN, LIN, FA] model):
       Layer sweep L in {0 (Emb), 2 (LIN), 3 (1st FA), 4 (LIN), 7 (2nd FA)}
  2. `mlx-community/Llama-3.2-3B-Instruct-4bit` (Meta Pure-GQA Transformer family):
       Layer sweep L in {0 (Emb), 2, 4, 6, 8}

Evaluates Text Oracle, Closed-Form Ridge (`l2_norm` & `per_dim_std`), and Shuffled Control
on 30 Held-Out Spoken QA + 10 Voice Intents + 50 Strictly Unseen LibriSpeech Human Speakers.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

from exp_l5_ridge_audio import (
    HELD_OUT_INTENTS,
    HELD_OUT_QA,
    SYS_QA_PROMPT,
    build_fit_sentences,
    pool_to_k_bins,
)
from exp_ridge_extract_cache import load_librispeech_splits
from exp_ridge_scale_ablation import SYS_REPEAT_PROMPT, compute_repeat_metrics, get_test_k


class GenericMLXBackend:
    """Unified MLX backend supporting Qwen3.5 (Hybrid), Qwen3 (Pure GQA), and Llama-3.2 (Pure GQA)."""

    def __init__(self, model_id: str, family: str) -> None:
        self.model_id = model_id
        self.family = family  # "qwen35" or "llama"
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
        for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"):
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
        slot_ids = self.tokenizer.encode(" audio", add_special_tokens=False)
        slot_tok = slot_ids[-1]
        return prefix_ids, suffix_ids, slot_tok

    def extract_layer_states(
        self,
        texts: List[str],
        capture_layers: List[int],
    ) -> Dict[int, List[np.ndarray]]:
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

            if (idx + 1) % 700 == 0 or (idx + 1) == len(texts):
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
        del self.model, self.lm, self.inner
        gc.collect()
        mx.clear_cache()


def fit_ridge_1280(
    X_list: List[np.ndarray],
    Y_list: List[np.ndarray],
    lambdas: Tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
) -> Dict[str, Any]:
    t0 = time.monotonic()
    n = len(X_list)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = max(20, int(round(0.1 * n)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr = np.concatenate([X_list[i] for i in tr_idx], axis=0).astype(np.float64)
    Y_tr = np.concatenate([Y_list[i] for i in tr_idx], axis=0).astype(np.float64)
    X_va = np.concatenate([X_list[i] for i in val_idx], axis=0).astype(np.float64)
    Y_va = np.concatenate([Y_list[i] for i in val_idx], axis=0).astype(np.float64)

    xm_tr = X_tr.mean(axis=0, keepdims=True)
    ym_tr = Y_tr.mean(axis=0, keepdims=True)
    Xc, Yc = X_tr - xm_tr, Y_tr - ym_tr
    D = Xc.shape[1]
    G, C = Xc.T @ Xc, Xc.T @ Yc
    eye = np.eye(D, dtype=np.float64)

    Xva_c = X_va - xm_tr
    Yva_norms = np.linalg.norm(Y_va, axis=-1) + 1e-8
    best_lam, best_cos, best_Yva_hat = lambdas[0], -1e9, None
    for lam in lambdas:
        W_try = np.linalg.solve(G + lam * eye, C)
        Yhat = Xva_c @ W_try + ym_tr
        cos = float(np.mean(np.sum(Yhat * Y_va, axis=-1) / ((np.linalg.norm(Yhat, axis=-1) + 1e-8) * Yva_norms)))
        if cos > best_cos:
            best_cos, best_lam, best_Yva_hat = cos, lam, Yhat

    assert best_Yva_hat is not None
    std_true = np.std(Y_va - ym_tr, axis=0, keepdims=True)
    std_hat = np.std(best_Yva_hat - ym_tr, axis=0, keepdims=True)
    dim_gain = np.clip(std_true / (std_hat + 1e-5), 0.5, 3.0).astype(np.float32)

    X_all = np.concatenate(X_list, axis=0).astype(np.float64)
    Y_all = np.concatenate(Y_list, axis=0).astype(np.float64)
    xm = X_all.mean(axis=0, keepdims=True)
    ym = Y_all.mean(axis=0, keepdims=True)
    W = np.linalg.solve((X_all - xm).T @ (X_all - xm) + best_lam * eye, (X_all - xm).T @ (Y_all - ym))
    ref_norm = float(np.mean(np.linalg.norm(Y_all, axis=-1)))

    return {
        "W": W.astype(np.float32),
        "xm": xm.astype(np.float32),
        "ym": ym.astype(np.float32),
        "dim_gain": dim_gain,
        "ref_norm": ref_norm,
        "lambda": float(best_lam),
        "val_cos": float(best_cos),
        "fit_sec": round(time.monotonic() - t0, 2),
    }


def eval_model_ridge(
    label: str,
    llm: GenericMLXBackend,
    patch_layer: int,
    ridge: Dict[str, Any],
    shrink_mode: str,
    avg_fpt: float,
    test_qa_items: List[Dict[str, Any]],
    test_qa_l32: List[np.ndarray],
    test_libri_texts: List[str],
    test_libri_l32: List[np.ndarray],
    shuffled: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    n_qa, n_int = len(HELD_OUT_QA), len(HELD_OUT_INTENTS)
    qa_pass, int_pass = 0, 0

    def _pred(X_t: np.ndarray) -> np.ndarray:
        Yc = (X_t - ridge["xm"]) @ ridge["W"]
        Y_hat = (Yc * ridge["dim_gain"] + ridge["ym"]) if shrink_mode == "per_dim_std" else (Yc + ridge["ym"])
        norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
        return (Y_hat * (ridge["ref_norm"] / norms)).astype(np.float32)

    for i, item in enumerate(test_qa_items):
        src = (i + 17) % len(test_qa_items) if shuffled else i
        k_t = get_test_k(test_qa_l32[src].shape[0], "token_aligned", avg_fpt)
        X_t = pool_to_k_bins(test_qa_l32[src].astype(np.float32), k_t)
        resp = llm.generate_with_patch(llm.qa_prefix, llm.qa_suffix, patch_layer, _pred(X_t), max_new_tokens=28)
        ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
        if i < n_qa:
            qa_pass += int(ok)
        else:
            int_pass += int(ok)

    wf1s, cf1s, waccs = [], [], []
    for i, ref_txt in enumerate(test_libri_texts):
        src = (i + 23) % len(test_libri_texts) if shuffled else i
        k_t = get_test_k(test_libri_l32[src].shape[0], "token_aligned", avg_fpt)
        X_t = pool_to_k_bins(test_libri_l32[src].astype(np.float32), k_t)
        resp = llm.generate_with_patch(llm.rep_prefix, llm.rep_suffix, patch_layer, _pred(X_t), max_new_tokens=36)
        m = compute_repeat_metrics(ref_txt, resp)
        wf1s.append(m["word_f1"])
        cf1s.append(m["content_f1"])
        waccs.append(m["word_acc"])

    mx.clear_cache()
    sec = round(time.monotonic() - t0, 1)
    wf1 = round(100.0 * float(np.mean(wf1s)), 1)
    cf1 = round(100.0 * float(np.mean(cf1s)), 1)
    wacc = round(100.0 * float(np.mean(waccs)), 1)

    rec = {
        "label": label,
        "L": patch_layer,
        "layer_type": llm.layer_types[patch_layer],
        "shrink_mode": shrink_mode,
        "lambda": ridge["lambda"],
        "val_cos": round(ridge["val_cos"], 4),
        "fit_sec": ridge["fit_sec"],
        "eval_sec": sec,
        "qa_pass": qa_pass,
        "qa_pct": round(100.0 * qa_pass / n_qa, 1),
        "int_pass": int_pass,
        "int_pct": round(100.0 * int_pass / n_int, 1),
        "libri_word_f1": wf1,
        "libri_content_f1": cf1,
        "libri_word_acc": wacc,
        "shuffled": shuffled,
    }
    print(
        f"  [{label:36s}] L={patch_layer}({llm.layer_types[patch_layer]:3s}) lam={ridge['lambda']:5g} "
        f"cos={ridge['val_cos']:.4f} | QA={qa_pass:2d}/30 ({rec['qa_pct']:5.1f}%) "
        f"Int={int_pass:2d}/10 ({rec['int_pct']:5.1f}%) | Libri50 WF1={wf1:4.1f}% CF1={cf1:4.1f}% WAcc={wacc:4.1f}% ({sec}s)",
        flush=True,
    )
    return rec


def run_family(
    tag: str,
    model_id: str,
    family: str,
    layers: List[int],
    all_fit_texts: List[str],
    X_utt_list: List[np.ndarray],
    avg_fpt_q35: float,
    test_qa_items: List[Dict[str, Any]],
    test_qa_l32: List[np.ndarray],
    test_libri_texts: List[str],
    test_libri_l32: List[np.ndarray],
) -> Dict[str, Any]:
    print(f"\n================ {tag}: {model_id} ================", flush=True)
    llm = GenericMLXBackend(model_id, family)

    # 1. Text Oracle (QA + Intent + Libri50)
    t0 = time.monotonic()
    qa_ora, int_ora = 0, 0
    for i, item in enumerate(test_qa_items):
        resp = llm.generate_text_oracle(item["spoken"], llm.qa_prefix, llm.qa_suffix, max_new_tokens=28)
        ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
        if i < len(HELD_OUT_QA):
            qa_ora += int(ok)
        else:
            int_ora += int(ok)
    wf1s, cf1s, waccs = [], [], []
    for ref_txt in test_libri_texts:
        resp = llm.generate_text_oracle(ref_txt, llm.rep_prefix, llm.rep_suffix, max_new_tokens=36)
        m = compute_repeat_metrics(ref_txt, resp)
        wf1s.append(m["word_f1"])
        cf1s.append(m["content_f1"])
        waccs.append(m["word_acc"])
    oracle_rec = {
        "qa_pass": qa_ora,
        "qa_pct": round(100.0 * qa_ora / len(HELD_OUT_QA), 1),
        "int_pass": int_ora,
        "int_pct": round(100.0 * int_ora / len(HELD_OUT_INTENTS), 1),
        "libri_word_f1": round(100.0 * float(np.mean(wf1s)), 1),
        "libri_content_f1": round(100.0 * float(np.mean(cf1s)), 1),
        "libri_word_acc": round(100.0 * float(np.mean(waccs)), 1),
        "sec": round(time.monotonic() - t0, 1),
    }
    print(
        f"  [Text Oracle {tag}] QA={qa_ora}/30 ({oracle_rec['qa_pct']}%) "
        f"Int={int_ora}/10 ({oracle_rec['int_pct']}%) | Libri50 WF1={oracle_rec['libri_word_f1']}% ({oracle_rec['sec']}s)",
        flush=True,
    )

    # 2. Extract hidden states across requested layers
    states_by_L = llm.extract_layer_states(all_fit_texts, layers)

    # Re-bin X_utt_list if this model's tokenizer differs from Qwen3.5 (exact 1-to-1 if same length!)
    target_lens = [s.shape[0] for s in states_by_L[layers[0]]]
    q35_lens = [x.shape[0] for x in X_utt_list]
    if target_lens == q35_lens:
        X_aligned = [x.astype(np.float32) for x in X_utt_list]
        avg_fpt = avg_fpt_q35
        print(f"  [Align] Exact 1-to-1 tokenizer match with Qwen3.5 ({sum(target_lens)} rows)!", flush=True)
    else:
        X_aligned = [pool_to_k_bins(x.astype(np.float32), n_tok) for x, n_tok in zip(X_utt_list, target_lens)]
        ratio = float(np.median(np.array(q35_lens, dtype=np.float32) / np.maximum(1.0, np.array(target_lens, dtype=np.float32))))
        avg_fpt = avg_fpt_q35 * ratio
        print(f"  [Align] Re-binned to {family} tokenizer ({sum(target_lens)} rows, avg_fpt={avg_fpt:.2f})", flush=True)

    # 3. Layer sweep with l2_norm
    sweep_recs = []
    fitted = {}
    for L in layers:
        Y_list = [s.astype(np.float32) for s in states_by_L[L]]
        ridge = fit_ridge_1280(X_aligned, Y_list)
        fitted[L] = ridge
        rec = eval_model_ridge(
            f"{tag}_L{L}_l2", llm, L, ridge, "l2_norm", avg_fpt,
            test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
        )
        sweep_recs.append(rec)

    best_rec = max(sweep_recs, key=lambda r: (r["qa_pass"] + r["int_pass"]) * 2.5 + r["libri_word_f1"])
    best_L = best_rec["L"]
    best_perdim = eval_model_ridge(
        f"{tag}_L{best_L}_perdim", llm, best_L, fitted[best_L], "per_dim_std", avg_fpt,
        test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
    )
    shuf_rec = eval_model_ridge(
        f"{tag}_L{best_L}_SHUFFLED", llm, best_L, fitted[best_L], "l2_norm", avg_fpt,
        test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
        shuffled=True,
    )

    llm.unload()
    return {
        "model": model_id,
        "family": family,
        "num_layers": len(llm.layer_types),
        "hidden_size": llm.hidden_size,
        "layer_types": llm.layer_types,
        "text_oracle": oracle_rec,
        "layer_sweep": sweep_recs,
        "best_layer": best_L,
        "best_layer_perdim": best_perdim,
        "shuffled_control": shuf_rec,
    }


def main() -> None:
    t_all = time.monotonic()
    cache_path = Path("artifacts/ridge_vs_mlp/turbo_l32_N3480.npz")
    ds = np.load(cache_path, allow_pickle=True)
    X_flat = ds["X_fit_flat"]
    offsets = ds["offsets"]
    avg_fpt_q35 = float(ds["avg_fpt"][0])
    test_qa_l32 = list(ds["test_qa_l32"])
    test_libri_l32 = list(ds["test_libri_l32"])
    test_libri_texts = list(ds["test_libri_texts"])
    test_qa_items = HELD_OUT_QA + HELD_OUT_INTENTS

    fit_tts_texts = build_fit_sentences()
    libri_train, _ = load_librispeech_splits(max_train=3200, max_val=50)
    all_fit_texts = fit_tts_texts + [x[1] for x in libri_train]
    assert len(all_fit_texts) == len(offsets) - 1, f"Mismatch: {len(all_fit_texts)} vs {len(offsets) - 1}"
    X_utt_list = [X_flat[offsets[i] : offsets[i + 1]] for i in range(len(all_fit_texts))]

    out: Dict[str, Any] = {
        "encoder": "openai/whisper-large-v3-turbo (L32, 1280-d)",
        "n_fit": len(all_fit_texts),
        "models": {},
    }

    # 1. Qwen3.5-2B (24L Hybrid [LIN, LIN, LIN, FA])
    out["models"]["qwen35_2b"] = run_family(
        "q35_2B", "mlx-community/Qwen3.5-2B-MLX-4bit", "qwen35",
        [0, 2, 3, 4, 7],
        all_fit_texts, X_utt_list, avg_fpt_q35,
        test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
    )

    # 2. Meta Llama-3.2-3B-Instruct (28L Pure-GQA)
    out["models"]["llama32_3b"] = run_family(
        "llama32_3B", "mlx-community/Llama-3.2-3B-Instruct-4bit", "llama",
        [0, 2, 4, 6, 8],
        all_fit_texts, X_utt_list, avg_fpt_q35,
        test_qa_items, test_qa_l32, test_libri_texts, test_libri_l32,
    )

    out["total_sec"] = round(time.monotonic() - t_all, 1)
    out_dir = Path("artifacts/ridge_cross_family")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== DONE Experiment #2! Saved -> {out_path} ({out['total_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
