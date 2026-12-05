"""Train Path B: Closed-Form L4 Ridge Warm-Start + MLX End-to-End Gradient Fine-Tuning of
`L4DualStreamAudioProjector` into Frozen 4-Bit MLX `Qwen3-4B-Instruct-2507-4bit`.

Zero Whisper text decoder. Zero VAD. Zero DSP AEC.
Evaluates at Step 0 (pure closed-form Ridge) and after every epoch on:
  1. Held-out UNSEEN-SPEAKER real human speech word accuracy (clean + speaker-echo-mixed)
  2. Held-out 30 unseen spoken QA questions (direct apples-to-apples vs 16.7% zero-grad Ridge!)
  3. Held-out Neural AEC specificity (`<WAIT />` on silence & pure MacBook speaker echo)
  4. Held-out Backchannel (`<CONTINUE />`) & Barge-In (`<STOP />`) recall

Usage:
  python train_path_b_l4_duplex.py --epochs 3 --batch_size 4 --lr 3e-4
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np

from data.build_path_b_dataset import (
    ASR_GROUNDING_SYSTEM_PROMPT,
    DUPLEX_AUDIO_SYSTEM_PROMPT,
    K_SLOTS,
    QA_AUDIO_SYSTEM_PROMPT,
)
from exp_l5_ridge_audio import (
    build_template_parts,
    extract_qwen_layer_states,
    fit_closed_form_ridge,
    pool_to_k_bins,
)
from model.l4_audio_projector import (
    L4DualStreamAudioProjector,
    build_audio_prompt_ids,
    forward_qwen_with_l4_patch,
    generate_qwen_with_l4_audio,
)


def _word_overlap_f1(pred: str, ref: str) -> float:
    p_toks = re.findall(r"[a-z0-9]+", pred.lower())
    r_toks = re.findall(r"[a-z0-9]+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    p_set, r_set = set(p_toks), set(r_toks)
    inter = len(p_set & r_set)
    return 2.0 * inter / (len(p_set) + len(r_set))


def pretokenize_examples(
    meta: List[Dict[str, str]],
    tokenizer: Any,
    n_slots: int = K_SLOTS,
) -> Tuple[Dict[str, Tuple[List[int], int, int]], List[Dict[str, Any]]]:
    """Pre-tokenize every training example once for fast batched MLX training."""
    sys_cache: Dict[str, Tuple[List[int], int, int]] = {}
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = tokenizer.eos_token_id

    rows: List[Dict[str, Any]] = []
    for idx, m in enumerate(meta):
        sys_p = m["sys"]
        if sys_p not in sys_cache:
            sys_cache[sys_p] = build_audio_prompt_ids(tokenizer, sys_p, n_slots=n_slots)
        prompt_ids, s_start, s_end = sys_cache[sys_p]
        tgt_ids = tokenizer.encode(m["target"], add_special_tokens=False) + [eos_id]
        rows.append(
            {
                "idx": idx,
                "sys": sys_p,
                "prompt_ids": prompt_ids,
                "slot_start": s_start,
                "slot_end": s_end,
                "tgt_ids": tgt_ids,
                "full_ids": prompt_ids + tgt_ids,
                "task": m["task"],
                "target": m["target"],
            }
        )
    return sys_cache, rows


def run_evaluation(
    tag: str,
    qwen_model: Any,
    tokenizer: Any,
    projector: L4DualStreamAudioProjector,
    va_mic: np.ndarray,
    va_asst: np.ndarray,
    va_meta: List[Dict[str, str]],
    qa_mic: np.ndarray,
    qa_asst: np.ndarray,
    qa_meta: List[Dict[str, Any]],
    patch_layer: int = 4,
) -> Dict[str, Any]:
    """Evaluate all 4 held-out suites: Real Speech, Unseen QA, Neural AEC, and Duplex Barge-In."""
    t0 = time.monotonic()
    asr_ids, asr_s, asr_e = build_audio_prompt_ids(tokenizer, ASR_GROUNDING_SYSTEM_PROMPT, n_slots=K_SLOTS)
    dup_ids, dup_s, dup_e = build_audio_prompt_ids(tokenizer, DUPLEX_AUDIO_SYSTEM_PROMPT, n_slots=K_SLOTS)
    qa_ids, qa_s, qa_e = build_audio_prompt_ids(tokenizer, QA_AUDIO_SYSTEM_PROMPT, n_slots=K_SLOTS)

    # 1. Held-out UNSEEN-SPEAKER real human speech (25 clean + 15 echo-mixed)
    clean_idxs = [i for i, m in enumerate(va_meta) if m["task"] == "real_speech_clean"][:25]
    echo_idxs = [i for i, m in enumerate(va_meta) if m["task"] == "real_speech_echo"][:15]
    clean_f1s, echo_f1s = [], []
    speech_samples = []
    for i in clean_idxs:
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, asr_ids, asr_s, asr_e, va_mic[i], va_asst[i], patch_layer, max_new_tokens=36)
        f1 = _word_overlap_f1(out, va_meta[i]["target"])
        clean_f1s.append(f1)
        if len(speech_samples) < 3:
            speech_samples.append(("CLEAN", va_meta[i]["target"], out, round(f1, 2)))
    for i in echo_idxs:
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, asr_ids, asr_s, asr_e, va_mic[i], va_asst[i], patch_layer, max_new_tokens=36)
        f1 = _word_overlap_f1(out, va_meta[i]["target"])
        echo_f1s.append(f1)
        if len(speech_samples) < 5:
            speech_samples.append(("ECHO ", va_meta[i]["target"], out, round(f1, 2)))

    # 2. Held-out Neural AEC (`<WAIT />` on pure speaker echo & silence)
    aec_idxs = [i for i, m in enumerate(va_meta) if m["task"] in ("neural_aec_wait", "silence_wait")][:25]
    aec_pass = 0
    for i in aec_idxs:
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, dup_ids, dup_s, dup_e, va_mic[i], va_asst[i], patch_layer, max_new_tokens=10)
        if "<WAIT" in out.upper():
            aec_pass += 1

    # 3. Held-out Backchannel (`<CONTINUE />`) & Barge-In (`<STOP />`)
    bc_idxs = [i for i, m in enumerate(va_meta) if m["task"] == "backchannel_continue"][:12]
    bc_pass = 0
    for i in bc_idxs:
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, dup_ids, dup_s, dup_e, va_mic[i], va_asst[i], patch_layer, max_new_tokens=10)
        if "<CONTINUE" in out.upper():
            bc_pass += 1

    bi_idxs = [i for i, m in enumerate(va_meta) if m["task"] == "voice_agent_bargein"][:12]
    bi_pass = 0
    barge_samples = []
    for i in bi_idxs:
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, dup_ids, dup_s, dup_e, va_mic[i], va_asst[i], patch_layer, max_new_tokens=40)
        ok = "<STOP" in out.upper()
        bi_pass += int(ok)
        if len(barge_samples) < 3:
            barge_samples.append((va_meta[i]["text"], out))

    # 4. Held-out 30 Unseen Spoken QA Questions + 10 Intents (same exact benchmark as exp_l5_ridge_audio!)
    qa_pass, qa_tot, int_pass, int_tot = 0, 0, 0, 0
    qa_hits = []
    for i, item in enumerate(qa_meta):
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, qa_ids, qa_s, qa_e, qa_mic[i], qa_asst[i], patch_layer, max_new_tokens=28)
        ok = bool(re.search(item["regex"], out, re.IGNORECASE))
        if item["is_qa"]:
            qa_tot += 1
            qa_pass += int(ok)
            if ok and len(qa_hits) < 5:
                qa_hits.append((item["spoken"], out))
        else:
            int_tot += 1
            int_pass += int(ok)

    mx.clear_cache()
    res = {
        "tag": tag,
        "unseen_speaker_clean_f1": round(100.0 * float(np.mean(clean_f1s)) if clean_f1s else 0.0, 1),
        "unseen_speaker_echo_f1": round(100.0 * float(np.mean(echo_f1s)) if echo_f1s else 0.0, 1),
        "neural_aec_wait_pct": round(100.0 * aec_pass / max(1, len(aec_idxs)), 1),
        "neural_aec_wait": f"{aec_pass}/{len(aec_idxs)}",
        "backchannel_continue": f"{bc_pass}/{len(bc_idxs)}",
        "bargein_stop": f"{bi_pass}/{len(bi_idxs)}",
        "heldout_qa": f"{qa_pass}/{qa_tot}",
        "heldout_qa_pct": round(100.0 * qa_pass / max(1, qa_tot), 1),
        "heldout_intent": f"{int_pass}/{int_tot}",
        "eval_sec": round(time.monotonic() - t0, 1),
    }
    print(
        f"\n================ EVAL [{tag}] ({res['eval_sec']:.1f}s) ================\n"
        f"  Unseen Human Speech Word-F1 : Clean={res['unseen_speaker_clean_f1']:5.1f}% | Thru-Echo={res['unseen_speaker_echo_f1']:5.1f}%\n"
        f"  Neural AEC (<WAIT> on echo) : {res['neural_aec_wait']:6s} ({res['neural_aec_wait_pct']:5.1f}%)\n"
        f"  Backchannel (<CONTINUE />)  : {res['backchannel_continue']:6s} | Barge-In (<STOP />): {res['bargein_stop']}\n"
        f"  Held-Out Unseen Spoken QA   : {res['heldout_qa']:6s} ({res['heldout_qa_pct']:5.1f}%) | Intent: {res['heldout_intent']}"
    )
    for kind, ref, pred, f1 in speech_samples:
        print(f"    [{kind} F1={f1:.2f}] REF: {ref[:52]:52s} | PRED: {pred[:58]}")
    for sp, ans in qa_hits[:4]:
        print(f"    [QA PASS] {sp:46s} -> {ans[:64]}")
    for sp, ans in barge_samples[:2]:
        print(f"    [BARGE  ] {sp:46s} -> {ans[:64]}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Path B L4 Dual-Stream Audio Projector (MLX).")
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--data_dir", type=str, default="artifacts/path_b_data")
    parser.add_argument("--out_dir", type=str, default="artifacts/path_b_l4_ckpt")
    parser.add_argument("--patch_layer", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    print(f"[Data] Loading Path B dataset from {data_dir}...")
    feats = np.load(data_dir / "features.npz")
    tr_mic, tr_asst = feats["tr_mic"].astype(np.float32), feats["tr_asst"].astype(np.float32)
    va_mic, va_asst = feats["va_mic"].astype(np.float32), feats["va_asst"].astype(np.float32)
    qa_mic, qa_asst = feats["qa_mic"].astype(np.float32), feats["qa_asst"].astype(np.float32)
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    tr_meta, va_meta, qa_meta = meta["train"], meta["val"], meta["heldout_qa"]

    print(f"[Qwen3] Loading frozen 4-bit {args.model}...")
    qwen_model, tokenizer = mlx_lm.load(args.model)
    qwen_model.freeze()

    projector = L4DualStreamAudioProjector(
        enc_dim=tr_mic.shape[-1],
        llm_dim=qwen_model.args.hidden_size,
        hidden_dim=1024,
        n_slots=K_SLOTS,
    )

    # -----------------------------------------------------------------------
    # Phase 1: Closed-Form Layer-4 Ridge Warm-Start (<3 seconds!)
    # -----------------------------------------------------------------------
    clean_fit_idxs = [i for i, m in enumerate(tr_meta) if m["task"] in ("real_speech_clean", "kokoro_grounding")][:360]
    fit_texts = [tr_meta[i]["text"] for i in clean_fit_idxs]
    print(f"\n[Phase 1] Extracting Qwen3 Layer-{args.patch_layer} target states on {len(fit_texts)} speech clips for Ridge warm-start...")
    prefix_ids, suffix_ids, _ = build_template_parts(tokenizer)
    l4_states = extract_qwen_layer_states(qwen_model, tokenizer, fit_texts, prefix_ids, suffix_ids, [args.patch_layer])[args.patch_layer]

    X_ridge = [tr_mic[i] for i in clean_fit_idxs]  # each [K=16, 768]
    Y_ridge = [pool_to_k_bins(st, K_SLOTS) for st in l4_states]  # each [K=16, 2560]
    W_r, xm_r, ym_r, best_lam, val_cos = fit_closed_form_ridge(
        X_ridge, Y_ridge, lambdas=(10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    )
    projector.init_from_ridge(W_r, xm_r, ym_r)
    mx.eval(projector.parameters())
    n_params = sum(v.size for _, v in nn.utils.tree_flatten(projector.parameters()))
    print(
        f"[Phase 1] Ridge warm-start loaded into L{args.patch_layer} projector! "
        f"best_lam={best_lam:g} | val_cos={val_cos:.4f} | trainable={n_params / 1e6:.2f}M params"
    )

    # Evaluate Step 0 (pure closed-form Ridge BEFORE any gradient steps!)
    eval_history: List[Dict[str, Any]] = []
    eval_history.append(
        run_evaluation("Step 0 (Ridge Warm-Start)", qwen_model, tokenizer, projector, va_mic, va_asst, va_meta, qa_mic, qa_asst, qa_meta, args.patch_layer)
    )

    # -----------------------------------------------------------------------
    # Phase 2: Batched MLX End-to-End Gradient Fine-Tuning of L4 Projector
    # -----------------------------------------------------------------------
    _, tr_rows = pretokenize_examples(tr_meta, tokenizer, n_slots=K_SLOTS)
    # Group batches by identical `sys` prompt so every item in a batch shares exact `(slot_start, slot_end)`!
    by_sys: Dict[str, List[Dict[str, Any]]] = {}
    for r in tr_rows:
        by_sys.setdefault(r["sys"], []).append(r)

    def _build_epoch_batches() -> List[List[Dict[str, Any]]]:
        batches: List[List[Dict[str, Any]]] = []
        for s_rows in by_sys.values():
            shuffled = list(s_rows)
            rng.shuffle(shuffled)
            for i in range(0, len(shuffled), args.batch_size):
                batches.append(shuffled[i : i + args.batch_size])
        rng.shuffle(batches)
        return batches

    total_steps = args.epochs * len(_build_epoch_batches())
    lr_schedule = optim.cosine_decay(args.lr, max(1, total_steps), args.lr * 0.08)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.01)
    pad_id = tokenizer.eos_token_id

    def batch_loss_fn(proj: L4DualStreamAudioProjector, mic_b: mx.array, asst_b: mx.array, ids_b: mx.array, mask_b: mx.array, s_start: int, s_end: int) -> mx.array:
        slots = proj(mic_b, asst_b)  # [B, K, 2560]
        logits = forward_qwen_with_l4_patch(qwen_model, ids_b, slots, s_start, s_end, patch_layer=args.patch_layer)
        # Shift next-token prediction over target tokens only!
        shift_logits = logits[:, :-1, :].astype(mx.float32)
        shift_targets = ids_b[:, 1:]
        shift_mask = mask_b[:, 1:]
        ce = nn.losses.cross_entropy(shift_logits, shift_targets, reduction="none")
        return mx.sum(ce * shift_mask) / mx.maximum(mx.sum(shift_mask), 1.0)

    loss_and_grad = nn.value_and_grad(projector, batch_loss_fn)

    best_score = -1.0
    step = 0
    t_train_start = time.monotonic()

    for ep in range(1, args.epochs + 1):
        batches = _build_epoch_batches()
        ep_losses: List[float] = []
        t_ep = time.monotonic()

        for b_idx, batch in enumerate(batches, start=1):
            B = len(batch)
            s_start = batch[0]["slot_start"]
            s_end = batch[0]["slot_end"]
            max_len = max(len(r["full_ids"]) for r in batch)

            ids_np = np.full((B, max_len), pad_id, dtype=np.int32)
            mask_np = np.zeros((B, max_len), dtype=np.float32)
            mic_np = np.stack([tr_mic[r["idx"]] for r in batch], axis=0)
            asst_np = np.stack([tr_asst[r["idx"]] for r in batch], axis=0)

            for bi, r in enumerate(batch):
                f_ids = r["full_ids"]
                p_len = len(r["prompt_ids"])
                ids_np[bi, : len(f_ids)] = f_ids
                mask_np[bi, p_len : len(f_ids)] = 1.0

            loss, grads = loss_and_grad(
                projector,
                mx.array(mic_np, dtype=mx.float32),
                mx.array(asst_np, dtype=mx.float32),
                mx.array(ids_np, dtype=mx.int32),
                mx.array(mask_np, dtype=mx.float32),
                s_start,
                s_end,
            )
            # Clip gradient norm for rock-solid Metal stability
            grads, _ = optim.clip_grad_norm(grads, max_norm=2.0)
            optimizer.update(projector, grads)
            mx.eval(projector.parameters(), optimizer.state, loss)

            loss_val = float(loss.item())
            ep_losses.append(loss_val)
            step += 1

            if b_idx % 80 == 0 or b_idx == len(batches):
                recent = float(np.mean(ep_losses[-40:]))
                elapsed = time.monotonic() - t_ep
                print(
                    f"  [Ep {ep}/{args.epochs}] batch {b_idx:3d}/{len(batches)} | "
                    f"loss={recent:.3f} | step_s={elapsed / b_idx:.2f}s | total={time.monotonic() - t_train_start:.0f}s",
                    flush=True,
                )
            if b_idx % 40 == 0:
                mx.clear_cache()

        ev = run_evaluation(f"Epoch {ep}", qwen_model, tokenizer, projector, va_mic, va_asst, va_meta, qa_mic, qa_asst, qa_meta, args.patch_layer)
        eval_history.append(ev)

        # Save latest + best checkpoint (composite score of real-speech F1, held-out QA, and neural AEC)
        projector.save_weights_npz(out_dir / "latest_projector.npz")
        comp = ev["unseen_speaker_clean_f1"] + ev["heldout_qa_pct"] + 0.5 * ev["neural_aec_wait_pct"]
        if comp > best_score:
            best_score = comp
            projector.save_weights_npz(out_dir / "best_projector.npz")
            print(f"  --> Saved NEW BEST L{args.patch_layer} projector -> {out_dir / 'best_projector.npz'} (score={comp:.1f})")

    cfg_meta = {
        "model": args.model,
        "encoder": "openai/whisper-small.en",
        "patch_layer": args.patch_layer,
        "enc_dim": int(tr_mic.shape[-1]),
        "llm_dim": int(qwen_model.args.hidden_size),
        "hidden_dim": 1024,
        "n_slots": K_SLOTS,
        "epochs": args.epochs,
        "eval_history": eval_history,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_meta, indent=2), encoding="utf-8")
    print(f"\nPath B Training COMPLETE! Saved checkpoints & metrics -> {out_dir}")


if __name__ == "__main__":
    main()
