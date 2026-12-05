"""2-minute Stage-2 QA & Dialogue Polish on top of Path B `best_projector.npz`.

Why: Stage 1 achieved 86.2% unseen human speech F1, 74.9% thru-echo F1, and 100% Neural AEC /
Backchannel / Barge-In, but had 0% QA training rows so Qwen3 often echoed questions back instead
of answering them. This tiny Stage-2 polish uses Qwen3's own text-oracle responses on the 180
ALREADY-ENCODED `kokoro_grounding` clips (strictly ZERO overlap with the 30 held-out QA questions!)
mixed with real-speech + neural AEC / backchannel / barge-in replay.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np

from data.build_path_b_dataset import (
    DUPLEX_AUDIO_SYSTEM_PROMPT,
    K_SLOTS,
    QA_AUDIO_SYSTEM_PROMPT,
)
from exp_l5_ridge_audio import build_template_parts, generate_text_oracle
from model.l4_audio_projector import (
    L4DualStreamAudioProjector,
    forward_qwen_with_l4_patch,
)
from train_path_b_l4_duplex import pretokenize_examples, run_evaluation


def main() -> None:
    data_dir = Path("artifacts/path_b_data")
    ckpt_dir = Path("artifacts/path_b_l4_ckpt")
    rng = random.Random(123)
    mx.random.seed(123)

    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    feats = np.load(data_dir / "features.npz")
    tr_mic, tr_asst = feats["tr_mic"].astype(np.float32), feats["tr_asst"].astype(np.float32)
    va_mic, va_asst = feats["va_mic"].astype(np.float32), feats["va_asst"].astype(np.float32)
    qa_mic, qa_asst = feats["qa_mic"].astype(np.float32), feats["qa_asst"].astype(np.float32)
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    tr_meta, va_meta, qa_meta = meta["train"], meta["val"], meta["heldout_qa"]

    qwen_model, tokenizer = mlx_lm.load(cfg["model"])
    qwen_model.freeze()
    patch_layer = int(cfg["patch_layer"])

    projector = L4DualStreamAudioProjector(
        enc_dim=int(cfg["enc_dim"]),
        llm_dim=int(cfg["llm_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        n_slots=int(cfg["n_slots"]),
    )
    projector.load_weights_npz(ckpt_dir / "best_projector.npz")
    mx.eval(projector.parameters())

    # 1. Generate Qwen3's own concise oracle replies for the 180 `kokoro_grounding` training clips!
    kg_idxs = [i for i, m in enumerate(tr_meta) if m["task"] == "kokoro_grounding"]
    prefix_ids, suffix_ids, _ = build_template_parts(tokenizer)
    print(f"[Stage 2] Generating Qwen3 oracle dialogue/QA targets for {len(kg_idxs)} training clips...", flush=True)
    t0 = time.monotonic()

    stage2_meta: List[Dict[str, str]] = []
    stage2_idxs: List[int] = []

    for i in kg_idxs:
        spoken = tr_meta[i]["text"]
        ans = generate_text_oracle(qwen_model, tokenizer, prefix_ids, suffix_ids, spoken, max_new_tokens=32)
        if ans:
            # Train under BOTH QA prompt and DUPLEX prompt so Qwen3 answers naturally instead of echoing!
            stage2_meta.append({"sys": QA_AUDIO_SYSTEM_PROMPT, "target": ans, "task": "stage2_qa", "text": spoken})
            stage2_idxs.append(i)
            stage2_meta.append({"sys": DUPLEX_AUDIO_SYSTEM_PROMPT, "target": ans, "task": "stage2_duplex_qa", "text": spoken})
            stage2_idxs.append(i)
    mx.clear_cache()
    print(f"  Generated {len(stage2_meta)} QA/dialogue pairs in {time.monotonic() - t0:.1f}s")

    # 2. Mix in replay of real-speech grounding + neural AEC + backchannel + voice-agent barge-in!
    replay_groups = {
        "real_speech_clean": 180,
        "real_speech_echo": 100,
        "neural_aec_wait": 120,
        "silence_wait": 40,
        "incomplete_wait": 60,
        "backchannel_continue": 60,
        "voice_agent_idle": 30,
        "voice_agent_bargein": 90,
    }
    for task_name, count in replay_groups.items():
        pool = [i for i, m in enumerate(tr_meta) if m["task"] == task_name]
        rng.shuffle(pool)
        for i in pool[:count]:
            stage2_meta.append(tr_meta[i])
            stage2_idxs.append(i)

    # Pre-tokenize and group by identical system prompt
    _, rows = pretokenize_examples(stage2_meta, tokenizer, n_slots=K_SLOTS)
    for r, orig_i in zip(rows, stage2_idxs):
        r["feat_idx"] = orig_i

    by_sys: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_sys.setdefault(r["sys"], []).append(r)

    batch_size = 4
    batches: List[List[Dict[str, Any]]] = []
    for ep in range(2):  # 2 fast polish epochs (~2 min total)
        ep_b: List[List[Dict[str, Any]]] = []
        for s_rows in by_sys.values():
            shuf = list(s_rows)
            rng.shuffle(shuf)
            for i in range(0, len(shuf), batch_size):
                ep_b.append(shuf[i : i + batch_size])
        rng.shuffle(ep_b)
        batches.extend(ep_b)

    lr_sched = optim.cosine_decay(1.2e-4, max(1, len(batches)), 1.5e-5)
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)
    pad_id = tokenizer.eos_token_id

    def batch_loss_fn(proj, mic_b, asst_b, ids_b, mask_b, s_start, s_end):
        slots = proj(mic_b, asst_b)
        logits = forward_qwen_with_l4_patch(qwen_model, ids_b, slots, s_start, s_end, patch_layer=patch_layer)
        shift_logits = logits[:, :-1, :].astype(mx.float32)
        shift_targets = ids_b[:, 1:]
        shift_mask = mask_b[:, 1:]
        ce = nn.losses.cross_entropy(shift_logits, shift_targets, reduction="none")
        return mx.sum(ce * shift_mask) / mx.maximum(mx.sum(shift_mask), 1.0)

    loss_and_grad = nn.value_and_grad(projector, batch_loss_fn)
    losses: List[float] = []
    t_tr = time.monotonic()

    print(f"[Stage 2] Running {len(batches)} polish batches (2 epochs over {len(rows)} mixed QA+duplex+speech rows)...", flush=True)
    for step, batch in enumerate(batches, start=1):
        B = len(batch)
        s_start = batch[0]["slot_start"]
        s_end = batch[0]["slot_end"]
        max_len = max(len(r["full_ids"]) for r in batch)

        ids_np = np.full((B, max_len), pad_id, dtype=np.int32)
        mask_np = np.zeros((B, max_len), dtype=np.float32)
        mic_np = np.stack([tr_mic[r["feat_idx"]] for r in batch], axis=0)
        asst_np = np.stack([tr_asst[r["feat_idx"]] for r in batch], axis=0)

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
        grads, _ = optim.clip_grad_norm(grads, max_norm=2.0)
        optimizer.update(projector, grads)
        mx.eval(projector.parameters(), optimizer.state, loss)
        losses.append(float(loss.item()))

        if step % 100 == 0 or step == len(batches):
            print(f"  [Stage 2] step {step:3d}/{len(batches)} | loss={float(np.mean(losses[-40:])):.3f} | elapsed={time.monotonic()-t_tr:.0f}s", flush=True)
        if step % 40 == 0:
            mx.clear_cache()

    ev = run_evaluation("Stage 2 (QA+Duplex Polish)", qwen_model, tokenizer, projector, va_mic, va_asst, va_meta, qa_mic, qa_asst, qa_meta, patch_layer)
    projector.save_weights_npz(ckpt_dir / "stage2_projector.npz")

    # Promote to best_projector.npz if QA improved while maintaining strong speech & AEC!
    prev_best = cfg["eval_history"][-1]
    if ev["heldout_qa_pct"] >= prev_best["heldout_qa_pct"] and ev["neural_aec_wait_pct"] >= 90.0:
        projector.save_weights_npz(ckpt_dir / "best_projector.npz")
        print(f"  --> Promoted Stage-2 projector to {ckpt_dir / 'best_projector.npz'}!")
    cfg["eval_history"].append(ev)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
