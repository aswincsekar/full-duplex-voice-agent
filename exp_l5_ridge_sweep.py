"""Fast 30s follow-up sweep on cached Whisper-base.en encoder features:
Tests norm-matched Ridge, wider lambda grid (up to 1e5), pure 512-d vs context features,
K in {4, 8, 12}, and L in {4, 6, 8} on Qwen3-4B with ZERO transcripts!
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Dict, List, Tuple

import mlx.core as mx
import mlx_lm
import numpy as np

from exp_l5_ridge_audio import (
    HELD_OUT_INTENTS,
    HELD_OUT_QA,
    apply_ridge,
    build_fit_sentences,
    build_slot_features,
    build_template_parts,
    extract_qwen_layer_states,
    fit_closed_form_ridge,
    generate_with_layer_patch,
    pool_to_k_bins,
)


def match_norms(Y_hat: np.ndarray, ref_mean_norm: float) -> np.ndarray:
    """Restore residual-stream L2 norm shrunk by Ridge regularization."""
    norms = np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8
    return (Y_hat * (ref_mean_norm / norms)).astype(np.float32)


def main() -> None:
    fit_texts = build_fit_sentences()
    test_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_texts = [item["spoken"] for item in test_items]
    n_qa = len(HELD_OUT_QA)

    cache = np.load("artifacts/l5_ridge_exp/whisper_encoder_cache.npz", allow_pickle=True)
    fit_enc = list(cache["fit_feats"])
    test_enc = list(cache["test_feats"])

    model, tokenizer = mlx_lm.load("mlx-community/Qwen3-4B-Instruct-2507-4bit")
    prefix_ids, suffix_ids, slot_tok = build_template_parts(tokenizer)

    layers = [4, 6, 8]
    fit_states = extract_qwen_layer_states(model, tokenizer, fit_texts, prefix_ids, suffix_ids, layers)
    test_states = extract_qwen_layer_states(model, tokenizer, test_texts, prefix_ids, suffix_ids, layers)

    lambdas = (10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0)
    sweep = [
        {"label": "L=4, K=8, pure512, norm-matched", "L": 4, "K": 8, "gctx": False, "norm": True},
        {"label": "L=6, K=4, pure512, norm-matched", "L": 6, "K": 4, "gctx": False, "norm": True},
        {"label": "L=6, K=8, pure512, raw", "L": 6, "K": 8, "gctx": False, "norm": False},
        {"label": "L=6, K=8, pure512, norm-matched", "L": 6, "K": 8, "gctx": False, "norm": True},
        {"label": "L=6, K=8, ctx1032, norm-matched", "L": 6, "K": 8, "gctx": True, "norm": True},
        {"label": "L=6, K=12, pure512, norm-matched", "L": 6, "K": 12, "gctx": False, "norm": True},
        {"label": "L=8, K=8, pure512, norm-matched", "L": 8, "K": 8, "gctx": False, "norm": True},
    ]

    results = []
    for cfg in sweep:
        L, K, gctx, do_norm = cfg["L"], cfg["K"], cfg["gctx"], cfg["norm"]
        X_fit = [build_slot_features(seq, K, use_global_ctx=gctx) for seq in fit_enc]
        Y_fit = [pool_to_k_bins(st, K) for st in fit_states[L]]
        ref_norm = float(np.mean(np.linalg.norm(np.concatenate(Y_fit, axis=0), axis=-1)))

        W, xm, ym, lam, val_cos = fit_closed_form_ridge(X_fit, Y_fit, lambdas=lambdas)

        qa_pass = 0
        int_pass = 0
        passed_examples = []
        sample_outs = []
        t0 = time.monotonic()
        for i, item in enumerate(test_items):
            X_te = build_slot_features(test_enc[i], K, use_global_ctx=gctx)
            Y_hat = apply_ridge(X_te, W, xm, ym)
            if do_norm:
                Y_hat = match_norms(Y_hat, ref_norm)
            resp = generate_with_layer_patch(model, tokenizer, prefix_ids, suffix_ids, slot_tok, L, Y_hat)
            ok = bool(re.search(item["regex"], resp, re.IGNORECASE))
            if i < n_qa:
                qa_pass += int(ok)
            else:
                int_pass += int(ok)
            if ok:
                passed_examples.append((item["spoken"], resp))
            sample_outs.append({"id": item["id"], "spoken": item["spoken"], "output": resp, "pass": ok})
        mx.clear_cache()

        rec = {
            "label": cfg["label"],
            "L": L,
            "K": K,
            "lambda": lam,
            "val_cos": round(val_cos, 4),
            "qa_score": f"{qa_pass}/{n_qa}",
            "qa_pct": round(100.0 * qa_pass / n_qa, 1),
            "intent_score": f"{int_pass}/{len(HELD_OUT_INTENTS)}",
            "intent_pct": round(100.0 * int_pass / len(HELD_OUT_INTENTS), 1),
            "sec": round(time.monotonic() - t0, 1),
            "samples": sample_outs,
        }
        results.append(rec)
        print(
            f"\n>>> [{cfg['label']:34s}] lam={lam:6g} cos={val_cos:.4f} | "
            f"QA: {qa_pass:2d}/{n_qa} ({rec['qa_pct']:5.1f}%) | Intent: {int_pass:2d}/10 ({rec['intent_pct']:5.1f}%)"
        )
        for sp, ans in passed_examples[:6]:
            print(f"    [PASS] {sp:48s} -> {ans[:80]}")

    out_p = Path("artifacts/l5_ridge_exp/sweep_results.json")
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved sweep results -> {out_p}")


if __name__ == "__main__":
    main()
