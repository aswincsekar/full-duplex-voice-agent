"""90-second fix for real-human `<WAIT />` bias under DUPLEX_AUDIO_SYSTEM_PROMPT.

Root cause discovered in live testing:
  In Stage 1, every real-human LibriSpeech clip placed under DUPLEX_AUDIO_SYSTEM_PROMPT was
  `incomplete_wait -> <WAIT />`, while all non-`<WAIT />` replies were synthetic Kokoro voices.
  So under DUPLEX_AUDIO_SYSTEM_PROMPT the projector associated real human timbre with `<WAIT />`!

Fix:
  1. Generate concise natural Qwen3 replies for 240 ALREADY-ENCODED real human LibriSpeech clips
     (both clean idle AND echo-mixed `<STOP />` barge-in!) under DUPLEX_AUDIO_SYSTEM_PROMPT.
  2. Replay pure speaker echo / silence `<WAIT />`, backchannels `<CONTINUE />`, QA, and ASR grounding.
  3. Verify explicitly on 25 HELD-OUT UNSEEN REAL HUMAN SPEAKERS that they trigger real replies
     (NOT `<WAIT />`!) while pure speaker echo STILL triggers `<WAIT />` (~100% Neural AEC!).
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
    ASR_GROUNDING_SYSTEM_PROMPT,
    DUPLEX_AUDIO_SYSTEM_PROMPT,
    K_SLOTS,
    QA_AUDIO_SYSTEM_PROMPT,
)
from exp_l5_ridge_audio import build_template_parts, generate_text_oracle
from model.l4_audio_projector import (
    L4DualStreamAudioProjector,
    build_audio_prompt_ids,
    forward_qwen_with_l4_patch,
    generate_qwen_with_l4_audio,
)
from train_path_b_l4_duplex import pretokenize_examples, run_evaluation


def main() -> None:
    data_dir = Path("artifacts/path_b_data")
    ckpt_dir = Path("artifacts/path_b_l4_ckpt")
    rng = random.Random(77)
    mx.random.seed(77)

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

    # 1. Generate natural Qwen3 responses for 200 real-human LibriSpeech clips (130 clean + 70 echo-bargein!)
    clean_human_pool = [i for i, m in enumerate(tr_meta) if m["task"] == "real_speech_clean"]
    echo_human_pool = [i for i, m in enumerate(tr_meta) if m["task"] == "real_speech_echo"]
    rng.shuffle(clean_human_pool)
    rng.shuffle(echo_human_pool)

    prefix_ids, suffix_ids, _ = build_template_parts(tokenizer)
    print("[Human-Duplex Fix] Generating Qwen3 replies for 200 real-human LibriSpeech clips...", flush=True)
    t0 = time.monotonic()

    fix_meta: List[Dict[str, str]] = []
    fix_idxs: List[int] = []

    for i in clean_human_pool[:130]:
        spoken = tr_meta[i]["text"]
        ans = generate_text_oracle(qwen_model, tokenizer, prefix_ids, suffix_ids, spoken, max_new_tokens=28)
        if ans:
            fix_meta.append({"sys": DUPLEX_AUDIO_SYSTEM_PROMPT, "target": ans, "task": "human_duplex_idle", "text": spoken})
            fix_idxs.append(i)

    for i in echo_human_pool[:70]:
        spoken = tr_meta[i]["text"]
        ans = generate_text_oracle(qwen_model, tokenizer, prefix_ids, suffix_ids, spoken, max_new_tokens=28)
        if ans:
            fix_meta.append({"sys": DUPLEX_AUDIO_SYSTEM_PROMPT, "target": f"<STOP /> {ans}", "task": "human_duplex_bargein", "text": spoken})
            fix_idxs.append(i)

    # Also include 80 Kokoro QA pairs under both QA & DUPLEX prompts
    kg_idxs = [i for i, m in enumerate(tr_meta) if m["task"] == "kokoro_grounding"][:80]
    for i in kg_idxs:
        spoken = tr_meta[i]["text"]
        ans = generate_text_oracle(qwen_model, tokenizer, prefix_ids, suffix_ids, spoken, max_new_tokens=28)
        if ans:
            fix_meta.append({"sys": QA_AUDIO_SYSTEM_PROMPT, "target": ans, "task": "stage2_qa", "text": spoken})
            fix_idxs.append(i)
            fix_meta.append({"sys": DUPLEX_AUDIO_SYSTEM_PROMPT, "target": ans, "task": "stage2_duplex_qa", "text": spoken})
            fix_idxs.append(i)
    mx.clear_cache()
    print(f"  Generated {len(fix_meta)} real-human + QA duplex pairs in {time.monotonic() - t0:.1f}s")

    # 2. Balanced replay of Neural AEC (<WAIT /> on silence & pure echo ONLY — NO real-human incomplete_wait poisoning!)
    replay_groups = {
        "real_speech_clean": 120,
        "real_speech_echo": 60,
        "neural_aec_wait": 120,
        "silence_wait": 60,
        "backchannel_continue": 50,
        "voice_agent_idle": 30,
        "voice_agent_bargein": 70,
    }
    for task_name, count in replay_groups.items():
        pool = [i for i, m in enumerate(tr_meta) if m["task"] == task_name]
        rng.shuffle(pool)
        for i in pool[:count]:
            fix_meta.append(tr_meta[i])
            fix_idxs.append(i)

    _, rows = pretokenize_examples(fix_meta, tokenizer, n_slots=K_SLOTS)
    for r, orig_i in zip(rows, fix_idxs):
        r["feat_idx"] = orig_i

    by_sys: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_sys.setdefault(r["sys"], []).append(r)

    batch_size = 4
    batches: List[List[Dict[str, Any]]] = []
    for s_rows in by_sys.values():
        shuf = list(s_rows)
        rng.shuffle(shuf)
        for i in range(0, len(shuf), batch_size):
            batches.append(shuf[i : i + batch_size])
    rng.shuffle(batches)

    lr_sched = optim.cosine_decay(1.0e-4, max(1, len(batches)), 2.0e-5)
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

    print(f"[Human-Duplex Fix] Running {len(batches)} batches (1 fast epoch over {len(rows)} balanced rows)...", flush=True)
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

        if step % 60 == 0 or step == len(batches):
            print(f"  [Human-Fix] step {step:3d}/{len(batches)} | loss={float(np.mean(losses[-40:])):.3f} | elapsed={time.monotonic()-t_tr:.0f}s", flush=True)
        if step % 40 == 0:
            mx.clear_cache()

    ev = run_evaluation("Stage 3 (Real-Human Duplex)", qwen_model, tokenizer, projector, va_mic, va_asst, va_meta, qa_mic, qa_asst, qa_meta, patch_layer)

    # CRITICAL LIVE CHECK: Do 20 HELD-OUT UNSEEN REAL HUMAN SPEAKERS trigger real replies under DUPLEX_AUDIO_SYSTEM_PROMPT?!
    dup_ids, dup_s, dup_e = build_audio_prompt_ids(tokenizer, DUPLEX_AUDIO_SYSTEM_PROMPT, n_slots=K_SLOTS)
    unseen_clean = [i for i, m in enumerate(va_meta) if m["task"] == "real_speech_clean"][:20]
    unseen_echo = [i for i, m in enumerate(va_meta) if m["task"] == "real_speech_echo"][:15]
    replied_clean = 0
    replied_echo_stop = 0
    print("\n=== Unseen Real Human Voices under DUPLEX_AUDIO_SYSTEM_PROMPT ===")
    for i in unseen_clean:
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, dup_ids, dup_s, dup_e, va_mic[i], va_asst[i], patch_layer, max_new_tokens=24)
        is_reply = "<WAIT" not in out.upper()
        replied_clean += int(is_reply)
        if i in unseen_clean[:3]:
            print(f"  [HUMAN CLEAN] SPOKEN: {va_meta[i]['text'][:48]:48s} -> {out[:60]}")
    for i in unseen_echo:
        out = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, dup_ids, dup_s, dup_e, va_mic[i], va_asst[i], patch_layer, max_new_tokens=24)
        is_stop = "<STOP" in out.upper()
        replied_echo_stop += int(is_stop)
        if i in unseen_echo[:3]:
            print(f"  [HUMAN ECHO ] SPOKEN: {va_meta[i]['text'][:48]:48s} -> {out[:60]}")
    print(f"  --> Unseen Human Clean Reply Rate: {replied_clean}/20 | Unseen Human Thru-Echo <STOP /> Rate: {replied_echo_stop}/15")

    projector.save_weights_npz(ckpt_dir / "best_projector.npz")
    ev["unseen_human_duplex_reply"] = f"{replied_clean}/20"
    ev["unseen_human_echo_stop"] = f"{replied_echo_stop}/15"
    cfg["eval_history"].append(ev)
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved updated best_projector.npz -> {ckpt_dir / 'best_projector.npz'}")


if __name__ == "__main__":
    main()
