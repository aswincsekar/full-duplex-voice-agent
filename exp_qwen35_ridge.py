"""Closed-Form Mid-Layer Ridge Audio Injection on Hybrid Qwen3.5-4B (Gated DeltaNet + Full Attention).

Apples-to-apples comparison with Qwen3-4B (pure GQA) using the exact same:
  - 280 fit sentences + 30 held-out spoken QA + 10 held-out voice intents
  - Cached frozen Whisper-base.en encoder features (`artifacts/l5_ridge_exp/whisper_encoder_cache.npz`)
  - Zero transcripts, zero gradients, closed-form Ridge regression

Specifically tests the Hybrid Architecture Boundary Hypothesis:
  Qwen3.5-4B has 32 layers repeating [LIN, LIN, LIN, FA] (Full Attention at L=3,7,11,15,19,23,27,31).
  Does mid-layer audio injection spike entering a Full-Attention layer (L=3, 7, 11) vs. inside
  Gated DeltaNet layers (L=0,1,2, 4,5,6, 8,9,10)?
"""

from __future__ import annotations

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
    apply_ridge,
    build_fit_sentences,
    build_slot_features,
    fit_closed_form_ridge,
    pool_to_k_bins,
)


def build_qwen35_template_parts(tokenizer: Any) -> Tuple[List[int], List[int], int]:
    """Return `(prefix_ids, suffix_ids, slot_tok)` with `enable_thinking=False`."""
    sentinel = "SENTINEL_USER_SPAN_XYZ"
    full = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYS_QA_PROMPT}, {"role": "user", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    pre_str, suf_str = full.split(sentinel)
    prefix_ids = tokenizer.encode(pre_str, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suf_str, add_special_tokens=False)
    slot_tok = tokenizer.encode(" audio", add_special_tokens=False)[0]
    return prefix_ids, suffix_ids, slot_tok


def extract_qwen35_layer_states(
    model: Any,
    tokenizer: Any,
    texts: List[str],
    prefix_ids: List[int],
    suffix_ids: List[int],
    capture_layers: List[int],
) -> Dict[int, List[np.ndarray]]:
    """Extract residual-stream hidden states entering each layer `L in capture_layers` over the user span."""
    inner = model.language_model.model
    max_L = max(capture_layers)
    cap_set = set(capture_layers)
    out: Dict[int, List[np.ndarray]] = {L: [] for L in capture_layers}
    p_len = len(prefix_ids)

    t0 = time.monotonic()
    for idx, txt in enumerate(texts):
        u_ids = tokenizer.encode(txt, add_special_tokens=False)
        full_ids = prefix_ids + u_ids + suffix_ids
        u_end = p_len + len(u_ids)

        x = mx.array([full_ids], dtype=mx.int32)
        h = inner.embed_tokens(x)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)

        if 0 in cap_set:
            mx.eval(h)
            out[0].append(np.array(h[0, p_len:u_end, :].astype(mx.float32)))

        for l_idx in range(max_L):
            layer = inner.layers[l_idx]
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=None)
            next_l = l_idx + 1
            if next_l in cap_set:
                mx.eval(h)
                out[next_l].append(np.array(h[0, p_len:u_end, :].astype(mx.float32)))

        if (idx + 1) % 100 == 0 or (idx + 1) == len(texts):
            mx.clear_cache()
            print(f"  [Qwen3.5 States] {idx + 1}/{len(texts)} sentences ({time.monotonic() - t0:.1f}s)")

    mx.clear_cache()
    return out


def _get_eos_ids(tokenizer: Any) -> set:
    eos_ids = {tokenizer.eos_token_id}
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return eos_ids


def generate_text_oracle_qwen35(
    model: Any,
    tokenizer: Any,
    prefix_ids: List[int],
    suffix_ids: List[int],
    text: str,
    max_new_tokens: int = 32,
) -> str:
    u_ids = tokenizer.encode(text, add_special_tokens=False)
    prompt_ids = prefix_ids + u_ids + suffix_ids
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)

    eos_ids = _get_eos_ids(tokenizer)
    gen_ids: List[int] = []
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        step_logits = model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(step_logits[0, -1, :]).item())
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_with_layer_patch_qwen35(
    model: Any,
    tokenizer: Any,
    prefix_ids: List[int],
    suffix_ids: List[int],
    slot_tok: int,
    patch_layer: int,
    patched_slots_np: np.ndarray,  # [K, D]
    max_new_tokens: int = 32,
) -> str:
    """Zero-transcript greedy generation: patch `[K, D]` into Layer `patch_layer` of Qwen3.5-4B."""
    lm = model.language_model
    inner = lm.model
    K = patched_slots_np.shape[0]
    prompt_ids = prefix_ids + [slot_tok] * K + suffix_ids
    slot_start = len(prefix_ids)
    slot_end = slot_start + K

    cache = make_prompt_cache(model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    h = inner.embed_tokens(x)
    fa_mask = create_attention_mask(h, cache[inner.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])
    patched_mx = mx.array(patched_slots_np[None, :, :]).astype(h.dtype)

    for l_idx, (layer, c) in enumerate(zip(inner.layers, cache)):
        if l_idx == patch_layer:
            h = mx.concatenate([h[:, :slot_start, :], patched_mx, h[:, slot_end:, :]], axis=1)
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=c)

    h_norm = inner.norm(h)
    if lm.args.tie_word_embeddings:
        logits = inner.embed_tokens.as_linear(h_norm[:, -1:, :])
    else:
        logits = lm.lm_head(h_norm[:, -1:, :])

    eos_ids = _get_eos_ids(tokenizer)
    gen_ids: List[int] = []
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        step_logits = model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def match_norms(Y_hat: np.ndarray, ref_mean_norm: float) -> np.ndarray:
    norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
    return (Y_hat * (ref_mean_norm / norms)).astype(np.float32)


def build_rich_slot_features(seq: np.ndarray, K: int) -> np.ndarray:
    """Per-slot mean + std + delta-mean concatenation (3*D per slot) capturing phonetic dynamics."""
    T, D = seq.shape
    edges = np.linspace(0, T, K + 1, dtype=int)
    means = np.zeros((K, D), dtype=np.float32)
    stds = np.zeros((K, D), dtype=np.float32)
    for k in range(K):
        a = edges[k]
        b = max(a + 1, edges[k + 1])
        chunk = seq[a:b]
        means[k] = chunk.mean(axis=0)
        stds[k] = chunk.std(axis=0)
    # Temporal neighbor context: [prev_mean, curr_mean, next_mean, curr_std] -> 4*D? Keep compact: [curr_mean, curr_std, diff]
    prev_m = np.vstack([means[:1], means[:-1]])
    next_m = np.vstack([means[1:], means[-1:]])
    return np.concatenate([means, stds, next_m - prev_m], axis=-1).astype(np.float32)


def main() -> None:
    model_id = "mlx-community/Qwen3.5-4B-MLX-4bit"
    print(f"=== Qwen3.5-4B Hybrid Mid-Layer Ridge Audio Injection Sweep ===")
    t_start = time.monotonic()

    fit_texts = build_fit_sentences()
    test_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_texts = [item["spoken"] for item in test_items]
    n_qa = len(HELD_OUT_QA)
    n_int = len(HELD_OUT_INTENTS)

    cache = np.load("artifacts/l5_ridge_exp/whisper_encoder_cache.npz", allow_pickle=True)
    fit_enc = list(cache["fit_feats"])
    test_enc = list(cache["test_feats"])
    print(f"[Data] Loaded cached Whisper-base.en features: n_fit={len(fit_enc)}, n_test={len(test_enc)}")

    model, tokenizer = mlx_lm.load(model_id)
    inner = model.language_model.model
    layer_types = ["LIN" if l.is_linear else "FA" for l in inner.layers]
    print(f"[Model] {model_id} | {len(layer_types)}L | D={model.language_model.args.hidden_size} | MLX={mx.get_active_memory()/1e9:.2f} GB")

    prefix_ids, suffix_ids, slot_tok = build_qwen35_template_parts(tokenizer)

    # 1. Text Oracle
    print("\n--- [1/4] Text Oracle (Full Text, enable_thinking=False) ---")
    t0 = time.monotonic()
    qa_pass, int_pass = 0, 0
    oracle_samples = []
    for i, item in enumerate(test_items):
        resp = generate_text_oracle_qwen35(model, tokenizer, prefix_ids, suffix_ids, item["spoken"])
        ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
        if i < n_qa:
            qa_pass += int(ok)
        else:
            int_pass += int(ok)
        oracle_samples.append({"id": item["id"], "spoken": item["spoken"], "output": resp, "pass": ok})
    text_oracle_rec = {
        "label": "Text Oracle (full text)",
        "qa_score": f"{qa_pass}/{n_qa}",
        "qa_pct": round(100.0 * qa_pass / n_qa, 1),
        "intent_score": f"{int_pass}/{n_int}",
        "intent_pct": round(100.0 * int_pass / n_int, 1),
        "sec": round(time.monotonic() - t0, 1),
        "samples": oracle_samples,
    }
    print(f">>> Text Oracle: QA={qa_pass}/{n_qa} ({text_oracle_rec['qa_pct']}%) | Intent={int_pass}/{n_int} ({text_oracle_rec['intent_pct']}%) | {text_oracle_rec['sec']}s")

    # Layers spanning multiple complete [LIN, LIN, LIN, FA] blocks
    sweep_layers = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 19, 23, 27]
    print(f"\n--- Extracting Qwen3.5-4B hidden states for {len(sweep_layers)} layers ---")
    fit_states = extract_qwen35_layer_states(model, tokenizer, fit_texts, prefix_ids, suffix_ids, sweep_layers)
    test_states = extract_qwen35_layer_states(model, tokenizer, test_texts, prefix_ids, suffix_ids, sweep_layers)

    # 2. Patched Text Oracle across LIN vs FA boundary layers
    oracle_layers = [0, 2, 3, 4, 6, 7, 8, 11, 12, 15, 19, 27]
    print("\n--- [2/4] Patched Text Oracle (K=8 pooled text states) across LIN vs FA layers ---")
    patched_oracle_results = []
    for L in oracle_layers:
        t0 = time.monotonic()
        qa_pass, int_pass = 0, 0
        for i, item in enumerate(test_items):
            Y_oracle = pool_to_k_bins(test_states[L][i], 8)
            resp = generate_with_layer_patch_qwen35(model, tokenizer, prefix_ids, suffix_ids, slot_tok, L, Y_oracle)
            ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
            if i < n_qa:
                qa_pass += int(ok)
            else:
                int_pass += int(ok)
        mx.clear_cache()
        ltype = layer_types[L]
        rec = {
            "L": L,
            "entering_layer_type": ltype,
            "K": 8,
            "qa_score": f"{qa_pass}/{n_qa}",
            "qa_pct": round(100.0 * qa_pass / n_qa, 1),
            "intent_score": f"{int_pass}/{n_int}",
            "intent_pct": round(100.0 * int_pass / n_int, 1),
            "sec": round(time.monotonic() - t0, 1),
        }
        patched_oracle_results.append(rec)
        print(f"  Patched Oracle L={L:2d} (entering {ltype:3s}) | QA={qa_pass:2d}/{n_qa} ({rec['qa_pct']:5.1f}%) | Int={int_pass:2d}/{n_int} ({rec['intent_pct']:5.1f}%)")

    # 3. Full Layer-by-Layer Closed-Form Ridge Audio Sweep (K=8, pure512, norm-matched)
    print("\n--- [3/4] Closed-Form Ridge Audio Injection Sweep (K=8, pure512, norm-matched) ---")
    lambdas = (10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0)
    X_fit_k8 = [build_slot_features(seq, 8, use_global_ctx=False) for seq in fit_enc]
    X_test_k8 = [build_slot_features(seq, 8, use_global_ctx=False) for seq in test_enc]

    ridge_layer_results = []
    best_L = 4
    best_total = -1
    for L in sweep_layers:
        Y_fit = [pool_to_k_bins(st, 8) for st in fit_states[L]]
        ref_norm = float(np.mean(np.linalg.norm(np.concatenate(Y_fit, axis=0), axis=-1)))
        W, xm, ym, lam, val_cos = fit_closed_form_ridge(X_fit_k8, Y_fit, lambdas=lambdas)

        t0 = time.monotonic()
        qa_pass, int_pass = 0, 0
        passed_examples = []
        samples = []
        for i, item in enumerate(test_items):
            Y_hat = match_norms(apply_ridge(X_test_k8[i], W, xm, ym), ref_norm)
            resp = generate_with_layer_patch_qwen35(model, tokenizer, prefix_ids, suffix_ids, slot_tok, L, Y_hat)
            ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
            if i < n_qa:
                qa_pass += int(ok)
            else:
                int_pass += int(ok)
            if ok:
                passed_examples.append((item["spoken"], resp))
            samples.append({"id": item["id"], "spoken": item["spoken"], "output": resp, "pass": ok})
        mx.clear_cache()

        ltype = layer_types[L]
        total = qa_pass + int_pass
        if total > best_total:
            best_total = total
            best_L = L

        rec = {
            "L": L,
            "entering_layer_type": ltype,
            "K": 8,
            "lambda": lam,
            "val_cos": round(val_cos, 4),
            "ref_norm": round(ref_norm, 2),
            "qa_score": f"{qa_pass}/{n_qa}",
            "qa_pct": round(100.0 * qa_pass / n_qa, 1),
            "intent_score": f"{int_pass}/{n_int}",
            "intent_pct": round(100.0 * int_pass / n_int, 1),
            "total": total,
            "sec": round(time.monotonic() - t0, 1),
            "samples": samples,
        }
        ridge_layer_results.append(rec)
        print(
            f"  Ridge L={L:2d} (entering {ltype:3s}) | lam={lam:6g} cos={val_cos:.4f} norm={ref_norm:5.1f} | "
            f"QA={qa_pass:2d}/{n_qa} ({rec['qa_pct']:5.1f}%) | Int={int_pass:2d}/{n_int} ({rec['intent_pct']:5.1f}%)"
        )
        for sp, ans in passed_examples[:3]:
            print(f"      [PASS] {sp:44s} -> {ans[:72]}")

    # 4. Ablations at top 2 layers (K sweep, rich 3D features, raw vs norm, shuffled control)
    ranked = sorted(ridge_layer_results, key=lambda r: (r["total"], r["qa_pct"]), reverse=True)
    top_layers = [ranked[0]["L"]]
    if len(ranked) > 1:
        top_layers.append(ranked[1]["L"])
    print(f"\n--- [4/4] Ablations at Top Layers {top_layers} + Shuffled Control at L={best_L} ---")

    ablation_results = []
    for L in top_layers:
        for cfg_name, K, feat_mode, do_norm in [
            (f"L={L} K=4 pure512 norm", 4, "pure", True),
            (f"L={L} K=8 pure512 raw", 8, "pure", False),
            (f"L={L} K=12 pure512 norm", 12, "pure", True),
            (f"L={L} K=16 pure512 norm", 16, "pure", True),
            (f"L={L} K=8 rich1536 norm", 8, "rich", True),
            (f"L={L} K=12 rich1536 norm", 12, "rich", True),
        ]:
            if feat_mode == "pure":
                Xf = [build_slot_features(seq, K, use_global_ctx=False) for seq in fit_enc]
                Xt = [build_slot_features(seq, K, use_global_ctx=False) for seq in test_enc]
            else:
                Xf = [build_rich_slot_features(seq, K) for seq in fit_enc]
                Xt = [build_rich_slot_features(seq, K) for seq in test_enc]
            Yf = [pool_to_k_bins(st, K) for st in fit_states[L]]
            ref_norm = float(np.mean(np.linalg.norm(np.concatenate(Yf, axis=0), axis=-1)))
            W, xm, ym, lam, val_cos = fit_closed_form_ridge(Xf, Yf, lambdas=lambdas)

            qa_pass, int_pass = 0, 0
            for i, item in enumerate(test_items):
                Y_hat = apply_ridge(Xt[i], W, xm, ym)
                if do_norm:
                    Y_hat = match_norms(Y_hat, ref_norm)
                resp = generate_with_layer_patch_qwen35(model, tokenizer, prefix_ids, suffix_ids, slot_tok, L, Y_hat)
                ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
                if i < n_qa:
                    qa_pass += int(ok)
                else:
                    int_pass += int(ok)
            mx.clear_cache()
            rec = {
                "label": cfg_name,
                "L": L,
                "entering_layer_type": layer_types[L],
                "K": K,
                "feat_mode": feat_mode,
                "norm_matched": do_norm,
                "lambda": lam,
                "val_cos": round(val_cos, 4),
                "qa_score": f"{qa_pass}/{n_qa}",
                "qa_pct": round(100.0 * qa_pass / n_qa, 1),
                "intent_score": f"{int_pass}/{n_int}",
                "intent_pct": round(100.0 * int_pass / n_int, 1),
                "total": qa_pass + int_pass,
            }
            ablation_results.append(rec)
            print(
                f"  [{cfg_name:24s}] lam={lam:6g} cos={val_cos:.4f} | "
                f"QA={qa_pass:2d}/{n_qa} ({rec['qa_pct']:5.1f}%) | Int={int_pass:2d}/{n_int} ({rec['intent_pct']:5.1f}%)"
            )

    # Shuffled Audio Control at best_L
    Yf = [pool_to_k_bins(st, 8) for st in fit_states[best_L]]
    ref_norm = float(np.mean(np.linalg.norm(np.concatenate(Yf, axis=0), axis=-1)))
    W, xm, ym, lam, val_cos = fit_closed_form_ridge(X_fit_k8, Yf, lambdas=lambdas)
    qa_shuf, int_shuf = 0, 0
    for i, item in enumerate(test_items):
        wrong_i = (i + 17) % len(test_items)
        Y_hat = match_norms(apply_ridge(X_test_k8[wrong_i], W, xm, ym), ref_norm)
        resp = generate_with_layer_patch_qwen35(model, tokenizer, prefix_ids, suffix_ids, slot_tok, best_L, Y_hat)
        ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
        if i < n_qa:
            qa_shuf += int(ok)
        else:
            int_shuf += int(ok)
    shuffled_rec = {
        "label": f"Shuffled Control (L={best_L}, K=8)",
        "L": best_L,
        "qa_score": f"{qa_shuf}/{n_qa}",
        "qa_pct": round(100.0 * qa_shuf / n_qa, 1),
        "intent_score": f"{int_shuf}/{n_int}",
        "intent_pct": round(100.0 * int_shuf / n_int, 1),
    }
    print(f"  [Shuffled Control L={best_L:2d}] QA={qa_shuf}/{n_qa} ({shuffled_rec['qa_pct']}%) | Int={int_shuf}/{n_int} ({shuffled_rec['intent_pct']}%)")

    out_dir = Path("artifacts/qwen35_ridge_exp")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    payload = {
        "model": model_id,
        "num_layers": len(layer_types),
        "layer_types": layer_types,
        "n_fit": len(fit_texts),
        "n_qa": n_qa,
        "n_intents": n_int,
        "text_oracle": text_oracle_rec,
        "patched_text_oracle": patched_oracle_results,
        "ridge_layer_sweep": ridge_layer_results,
        "ablations": ablation_results,
        "shuffled_control": shuffled_rec,
        "total_sec": round(time.monotonic() - t_start, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full Qwen3.5-4B Ridge results -> {out_path} ({payload['total_sec']}s)")


if __name__ == "__main__":
    main()
