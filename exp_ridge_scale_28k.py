"""Step 1B: Large-Scale Streaming Closed-Form Mid-Layer Ridge Scaling Curve (N = 3.5k -> 28k)
on Hybrid Qwen3.5-4B (L=3 FA) vs. Pure-GQA Qwen3-4B (L=6 FA).

Streams LibriSpeech `train-clean-100` (up to ~28,000 real multi-speaker human clips across
251+ speakers, strictly disjoint from dev-clean unseen test speakers) ONE PARQUET AT A TIME
into exact Streaming Gram-Matrix Accumulators (`G += X.T @ X`, `C += X.T @ Y`).

Key engineering features:
  - Constant O(D_x^2) RAM (<400 MB for Gram matrices) regardless of N!
  - Solves & checkpoints exact closed-form Ridge at every milestone (3480, 7000, 14000, 21000, 28000).
  - Separately tracks `acc_tts` (the 280 TTS clips) so exact Pure-LibriSpeech Zero-TTS Transfer
    at full scale is obtained algebraically (`S_libri = S_all - S_tts`) at zero extra cost!
  - Evaluates every milestone on 30 Held-Out Spoken QA + 10 Voice Intents + 50 Strictly Unseen
    LibriSpeech Human Speakers (both `l2_norm` and `per_dim_std`), plus Shuffled Control.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch

from data.generate_synthetic_bargein import TTSBackend
from exp_l5_ridge_audio import HELD_OUT_INTENTS, HELD_OUT_QA, build_fit_sentences
from exp_ridge_encoder_scaling import (
    StreamingRidgeAccumulator,
    build_mid_last_win3,
    eval_streaming_ridge,
)
from exp_ridge_extract_cache import SR, load_librispeech_splits
from exp_ridge_scale_ablation import LLMBackend


def subtract_accumulator(
    acc_all: StreamingRidgeAccumulator,
    acc_sub: StreamingRidgeAccumulator,
    val_drop_count: int = 0,
) -> StreamingRidgeAccumulator:
    """Return exact sufficient statistics for `(all \\ sub)` using linearity of sums & outer products."""
    acc_all.flush()
    acc_sub.flush()
    out = StreamingRidgeAccumulator(acc_all.d_x, acc_all.d_y, set())
    out.n_tr = acc_all.n_tr - acc_sub.n_tr
    out.n_utts_tr = acc_all.n_utts_tr - acc_sub.n_utts_tr
    out.sum_x_tr = acc_all.sum_x_tr - acc_sub.sum_x_tr
    out.sum_y_tr = acc_all.sum_y_tr - acc_sub.sum_y_tr
    out.sxx_tr = acc_all.sxx_tr - acc_sub.sxx_tr
    out.sxy_tr = acc_all.sxy_tr - acc_sub.sxy_tr
    out.sum_ynorm_tr = acc_all.sum_ynorm_tr - acc_sub.sum_ynorm_tr

    out.n_va = acc_all.n_va - acc_sub.n_va
    out.n_utts_va = acc_all.n_utts_va - acc_sub.n_utts_va
    out.sum_x_va = acc_all.sum_x_va - acc_sub.sum_x_va
    out.sum_y_va = acc_all.sum_y_va - acc_sub.sum_y_va
    out.sxx_va = acc_all.sxx_va - acc_sub.sxx_va
    out.sxy_va = acc_all.sxy_va - acc_sub.sxy_va
    out.sum_ynorm_va = acc_all.sum_ynorm_va - acc_sub.sum_ynorm_va

    # Drop the first `val_drop_count` val chunks (corresponding to acc_sub's val chunks added first)
    out.X_va_chunks = acc_all.X_va_chunks[val_drop_count:]
    out.Y_va_chunks = acc_all.Y_va_chunks[val_drop_count:]
    out.fpt_vals = acc_all.fpt_vals[len(acc_sub.fpt_vals) :]
    return out


def list_train100_parquets() -> List[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    repo_files = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
    pqs = sorted([f for f in repo_files if "clean/train.100/" in f and f.endswith(".parquet")])
    print(f"[LibriSpeech train-clean-100] Found {len(pqs)} parquet shards.", flush=True)
    return pqs


def load_parquet_shard(
    pq_name: str,
    exclude_spks: set[str],
    min_dur: float = 1.0,
    max_dur: float = 12.0,
) -> List[Tuple[np.ndarray, str, str]]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    local_pq = hf_hub_download(repo_id="openslr/librispeech_asr", filename=pq_name, repo_type="dataset")
    table = pq.ParquetFile(local_pq).read(columns=["audio", "text", "speaker_id"])
    items: List[Tuple[np.ndarray, str, str]] = []
    for aud, txt, spk in zip(table["audio"].to_pylist(), table["text"].to_pylist(), table["speaker_id"].to_pylist()):
        spk_s = str(spk)
        if spk_s in exclude_spks:
            continue
        raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
        w, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if w.ndim > 1:
            w = w[:, 0]
        dur = len(w) / float(sr)
        if min_dur <= dur <= max_dur:
            if sr != SR:
                n16 = int(round(len(w) * (SR / float(sr))))
                w = np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(w)), w).astype(np.float32)
            clean_txt = str(txt).strip().lower().capitalize() + "."
            items.append((w, clean_txt, spk_s))
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--whisper_id", type=str, default="openai/whisper-large-v3-turbo")
    parser.add_argument("--mid_layer", type=int, default=24)
    parser.add_argument("--max_total", type=int, default=28000)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--milestones", type=str, default="3480,7000,14000,21000,28000")
    parser.add_argument("--tag", type=str, default="turbo_28k")
    args = parser.parse_args()

    t_all = time.monotonic()
    out_dir = Path(f"artifacts/ridge_scale_{args.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    milestones = sorted([int(x) for x in args.milestones.split(",") if int(x) <= args.max_total])
    if args.max_total not in milestones:
        milestones.append(args.max_total)

    print(
        f"=== Step 1B: Streaming Ridge Scaling ({args.whisper_id} L{args.mid_layer}+last) -> N={args.max_total} ===\n"
        f"    Milestones: {milestones} | Output: {out_dir}",
        flush=True,
    )

    # 1. Prepare TTS (280 fit + 40 test) and dev-clean/test-clean baseline (3200 train + 50 unseen test)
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

    print("[2/4] Loading dev-clean + test-clean baseline & train-clean-100 shard list...", flush=True)
    libri_base_train, libri_val = load_librispeech_splits(max_train=3200, max_val=50)
    test_libri_wavs = [x[0] for x in libri_val]
    test_libri_texts = [x[1] for x in libri_val]
    unseen_spks = {x[2] for x in libri_val}
    seen_spks = {x[2] for x in libri_base_train}
    train100_pqs = list_train100_parquets()

    # 2. Load Whisper encoder + BOTH 4-bit LLMs (only ~5.9 GB total out of 24 GB unified RAM!)
    print(f"[3/4] Loading {args.whisper_id} (MPS FP16) + Qwen3.5-4B (L=3) + Qwen3-4B (L=6)...", flush=True)
    from transformers import WhisperFeatureExtractor, WhisperModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fe = WhisperFeatureExtractor.from_pretrained(args.whisper_id)
    w_model = WhisperModel.from_pretrained(args.whisper_id)
    d_enc = int(w_model.config.d_model)
    d_feat = 4 * d_enc
    del w_model.decoder
    dtype = torch.float16 if device == "mps" else torch.float32
    encoder = w_model.encoder.to(device=device, dtype=dtype).eval()
    del w_model

    # FP16 sanity check
    with torch.no_grad():
        chk_mel = fe([fit_tts_wavs[0]], sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        chk_out = encoder(chk_mel, output_hidden_states=True)
        if not (torch.isfinite(chk_out.last_hidden_state).all() and torch.isfinite(chk_out.hidden_states[args.mid_layer]).all()):
            print("  [Warn] FP16 non-finite on Whisper; falling back to float32!", flush=True)
            dtype = torch.float32
            encoder = encoder.to(dtype=dtype)

    # Extract test QA + test Libri50 features once
    def _extract_test_whisper(wavs: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        m_list, l_list = [], []
        for s in range(0, len(wavs), args.batch_size):
            b = wavs[s : s + args.batch_size]
            nfs = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in b]
            mel = fe(b, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.no_grad():
                out = encoder(mel, output_hidden_states=True)
                hm = out.hidden_states[args.mid_layer].cpu().numpy().astype(np.float16)
                hl = out.last_hidden_state.cpu().numpy().astype(np.float16)
            for bi, nf in enumerate(nfs):
                m_list.append(hm[bi, :nf, :])
                l_list.append(hl[bi, :nf, :])
        return m_list, l_list

    test_qa_mid, test_qa_last = _extract_test_whisper(test_qa_wavs)
    test_libri_mid, test_libri_last = _extract_test_whisper(test_libri_wavs)

    q35 = LLMBackend("mlx-community/Qwen3.5-4B-MLX-4bit", "qwen35")
    q3 = LLMBackend("mlx-community/Qwen3-4B-Instruct-2507-4bit", "qwen3")

    # Deterministic validation indices:
    # - 28 TTS clips + 320 dev/test-clean clips = 348 val clips inside the first 3480 utterances!
    # Keeping the validation set FIXED across all milestones ensures 100% comparable val_cos & dim_gain
    # AND keeps X_va_chunks compact (~5,000 rows, ~100 MB) even at N = 28,000!
    rng = np.random.default_rng(42)
    n_tts = len(fit_tts_texts)
    tts_val = set(int(x) for x in rng.choice(n_tts, size=28, replace=False))
    base_val = set(int(x) for x in (n_tts + rng.choice(len(libri_base_train), size=320, replace=False)))
    val_set = tts_val | base_val

    acc_q35 = StreamingRidgeAccumulator(d_feat, q35.hidden_size, val_set)
    acc_q3 = StreamingRidgeAccumulator(d_feat, q3.hidden_size, val_set)
    acc_q35_tts = StreamingRidgeAccumulator(d_feat, q35.hidden_size, tts_val)
    acc_q3_tts = StreamingRidgeAccumulator(d_feat, q3.hidden_size, tts_val)

    solved_milestones: Dict[int, Dict[str, Any]] = {}
    milestone_idx = 0
    total_processed = 0
    t_stream = time.monotonic()
    col_last_only = np.arange(2 * d_enc, 3 * d_enc, dtype=np.int64)
    col_mid_last_win3 = np.arange(0, 4 * d_enc, dtype=np.int64)

    def _check_milestone() -> None:
        nonlocal milestone_idx
        while milestone_idx < len(milestones) and total_processed >= milestones[milestone_idx]:
            m_n = milestones[milestone_idx]
            el = time.monotonic() - t_stream
            print(
                f"\n>>> [Milestone N={total_processed} (target {m_n}) | {len(seen_spks)} speakers | {el:.1f}s] "
                f"Solving exact closed-form Ridge (both last_only 1280-d and mid_last_win3 5120-d)...",
                flush=True,
            )
            r35_last = acc_q35.solve(col_last_only)
            r35_full = acc_q35.solve(col_mid_last_win3)
            r3_last = acc_q3.solve(col_last_only)
            r3_full = acc_q3.solve(col_mid_last_win3)
            solved_milestones[m_n] = {
                "actual_n": total_processed,
                "n_speakers": len(seen_spks),
                "stream_sec": round(el, 1),
                "q35_last": r35_last,
                "q35_full": r35_full,
                "q3_last": r3_last,
                "q3_full": r3_full,
            }
            # Save compact solved W checkpoint to disk immediately!
            np.savez_compressed(
                out_dir / f"ridge_N{m_n}.npz",
                W_q35_last=r35_last["W"], xm_q35_last=r35_last["xm"], ym_q35_last=r35_last["ym"], dg_q35_last=r35_last["dim_gain"],
                ref_q35_last=np.array([r35_last["ref_norm"], r35_last["avg_fpt"], r35_last["lambda"], r35_last["val_cos"]], dtype=np.float32),
                W_q35_full=r35_full["W"], xm_q35_full=r35_full["xm"], ym_q35_full=r35_full["ym"], dg_q35_full=r35_full["dim_gain"],
                ref_q35_full=np.array([r35_full["ref_norm"], r35_full["avg_fpt"], r35_full["lambda"], r35_full["val_cos"]], dtype=np.float32),
                W_q3_last=r3_last["W"], xm_q3_last=r3_last["xm"], ym_q3_last=r3_last["ym"], dg_q3_last=r3_last["dim_gain"],
                ref_q3_last=np.array([r3_last["ref_norm"], r3_last["avg_fpt"], r3_last["lambda"], r3_last["val_cos"]], dtype=np.float32),
                W_q3_full=r3_full["W"], xm_q3_full=r3_full["xm"], ym_q3_full=r3_full["ym"], dg_q3_full=r3_full["dim_gain"],
                ref_q3_full=np.array([r3_full["ref_norm"], r3_full["avg_fpt"], r3_full["lambda"], r3_full["val_cos"]], dtype=np.float32),
            )
            print(
                f"    Solved Qwen3.5 (last cos={r35_last['val_cos']:.4f}, full cos={r35_full['val_cos']:.4f}) | "
                f"Qwen3 (last cos={r3_last['val_cos']:.4f}, full cos={r3_full['val_cos']:.4f})",
                flush=True,
            )
            milestone_idx += 1

    def _process_chunk(
        wavs: List[np.ndarray],
        texts: List[str],
        is_tts: bool = False,
        chunk_label: str = "chunk",
    ) -> None:
        nonlocal total_processed
        if not wavs:
            return
        t_c = time.monotonic()
        st35 = q35.extract_layer_states(texts, [3])[3]
        st3 = q3.extract_layer_states(texts, [6])[6]

        for s in range(0, len(wavs), args.batch_size):
            e = min(len(wavs), s + args.batch_size)
            b_wavs = wavs[s:e]
            nfs = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in b_wavs]
            mel = fe(b_wavs, sampling_rate=SR, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.no_grad():
                out = encoder(mel, output_hidden_states=True)
                hm = out.hidden_states[args.mid_layer].cpu().numpy().astype(np.float32)
                hl = out.last_hidden_state.cpu().numpy().astype(np.float32)

            for bi, nf in enumerate(nfs):
                loc_i = s + bi
                utt_i = total_processed
                m_seq = hm[bi, :nf, :]
                l_seq = hl[bi, :nf, :]

                y35 = st35[loc_i]
                x35 = build_mid_last_win3(m_seq, l_seq, y35.shape[0])
                acc_q35.add_utterance(utt_i, x35, y35, nf)
                if is_tts:
                    acc_q35_tts.add_utterance(utt_i, x35, y35, nf)

                y3 = st3[loc_i]
                x3 = x35 if y3.shape[0] == y35.shape[0] else build_mid_last_win3(m_seq, l_seq, y3.shape[0])
                acc_q3.add_utterance(utt_i, x3, y3, nf)
                if is_tts:
                    acc_q3_tts.add_utterance(utt_i, x3, y3, nf)

                total_processed += 1
                if milestone_idx < len(milestones) and total_processed == milestones[milestone_idx]:
                    _check_milestone()

            if total_processed >= args.max_total:
                break

        del st35, st3
        if device == "mps":
            torch.mps.empty_cache()
        mx.clear_cache()
        gc.collect()
        print(
            f"  [Stream {chunk_label}] total={total_processed}/{args.max_total} "
            f"(chunk {time.monotonic() - t_c:.1f}s | elapsed {time.monotonic() - t_stream:.1f}s)",
            flush=True,
        )

    # Stream Chunk 0: 280 TTS + 3,200 dev/test-clean (exact N=3,480 baseline)
    _process_chunk(fit_tts_wavs, fit_tts_texts, is_tts=True, chunk_label="fit_tts_280")
    del fit_tts_wavs
    gc.collect()

    _process_chunk(
        [x[0] for x in libri_base_train],
        [x[1] for x in libri_base_train],
        is_tts=False,
        chunk_label="libri_base_3200",
    )
    del libri_base_train
    gc.collect()

    # Stream LibriSpeech train-clean-100 shards one by one up to max_total
    rng_py = random.Random(123)
    for sh_idx, pq_name in enumerate(train100_pqs):
        if total_processed >= args.max_total:
            break
        shard_items = load_parquet_shard(pq_name, exclude_spks=unseen_spks)
        rng_py.shuffle(shard_items)
        need = args.max_total - total_processed
        shard_items = shard_items[:need]
        for x in shard_items:
            seen_spks.add(x[2])
        _process_chunk(
            [x[0] for x in shard_items],
            [x[1] for x in shard_items],
            is_tts=False,
            chunk_label=f"train100_sh{sh_idx:02d}_{len(shard_items)}",
        )
        del shard_items
        gc.collect()

    # Catch final milestone if total_processed < max_total (e.g., if dataset ended slightly early)
    if total_processed not in {v["actual_n"] for v in solved_milestones.values()}:
        solved_milestones[total_processed] = {
            "actual_n": total_processed,
            "n_speakers": len(seen_spks),
            "stream_sec": round(time.monotonic() - t_stream, 1),
            "q35_last": acc_q35.solve(col_last_only),
            "q35_full": acc_q35.solve(col_mid_last_win3),
            "q3_last": acc_q3.solve(col_last_only),
            "q3_full": acc_q3.solve(col_mid_last_win3),
        }

    # Exact Pure-LibriSpeech Zero-TTS Transfer at FULL scale via Gram subtraction!
    print("\n--- Computing Exact Full-Scale Pure-LibriSpeech Zero-TTS Ridge (S_all - S_tts) ---", flush=True)
    acc_q35_lo = subtract_accumulator(acc_q35, acc_q35_tts, val_drop_count=len(acc_q35_tts.X_va_chunks))
    acc_q3_lo = subtract_accumulator(acc_q3, acc_q3_tts, val_drop_count=len(acc_q3_tts.X_va_chunks))
    r35_lo_last = acc_q35_lo.solve(col_last_only)
    r35_lo_full = acc_q35_lo.solve(col_mid_last_win3)
    r3_lo_last = acc_q3_lo.solve(col_last_only)
    r3_lo_full = acc_q3_lo.solve(col_mid_last_win3)

    # Unload Whisper encoder completely before running generation evaluations!
    del encoder, acc_q35, acc_q3, acc_q35_tts, acc_q3_tts, acc_q35_lo, acc_q3_lo
    if device == "mps":
        torch.mps.empty_cache()
    gc.collect()

    # 4. Evaluate ALL Milestones on Qwen3.5-4B (L=3 FA) and Qwen3-4B (L=6 FA)
    print("\n[4/4] Evaluating Scaling Curve Milestones on Qwen3.5-4B (L=3) & Qwen3-4B (L=6)...", flush=True)
    final_results: Dict[str, Any] = {
        "whisper_id": args.whisper_id,
        "mid_layer": args.mid_layer,
        "d_enc": d_enc,
        "total_utts_streamed": total_processed,
        "total_human_speakers": len(seen_spks),
        "qwen35_scaling": [],
        "qwen3_scaling": [],
    }

    sorted_ms = sorted(solved_milestones.keys())
    max_m = sorted_ms[-1]

    print("\n--- Qwen3.5-4B (L=3 FA) Scaling Curve ---", flush=True)
    for m_n in sorted_ms:
        pack = solved_milestones[m_n]
        for feat_tag, r_key in (("last1280", "q35_last"), ("full5120", "q35_full")):
            for sm in ("l2_norm", "per_dim_std"):
                rec = eval_streaming_ridge(
                    f"q35_N{pack['actual_n']}_{feat_tag}_{sm}", q35, 3, pack[r_key], sm,
                    test_qa_items, test_qa_mid, test_qa_last,
                    test_libri_texts, test_libri_mid, test_libri_last,
                    save_samples=(m_n == max_m),
                )
                rec["feat_tag"] = feat_tag
                rec["n_speakers"] = pack["n_speakers"]
                rec["stream_sec"] = pack["stream_sec"]
                final_results["qwen35_scaling"].append(rec)

    final_results["qwen35_libri_only"] = [
        eval_streaming_ridge(
            f"q35_LibriOnly_N{r35_lo_last['n_utts']}_last1280_l2", q35, 3, r35_lo_last, "l2_norm",
            test_qa_items, test_qa_mid, test_qa_last,
            test_libri_texts, test_libri_mid, test_libri_last,
            save_samples=True,
        ),
        eval_streaming_ridge(
            f"q35_LibriOnly_N{r35_lo_last['n_utts']}_last1280_perdim", q35, 3, r35_lo_last, "per_dim_std",
            test_qa_items, test_qa_mid, test_qa_last,
            test_libri_texts, test_libri_mid, test_libri_last,
        ),
        eval_streaming_ridge(
            f"q35_LibriOnly_N{r35_lo_full['n_utts']}_full5120_l2", q35, 3, r35_lo_full, "l2_norm",
            test_qa_items, test_qa_mid, test_qa_last,
            test_libri_texts, test_libri_mid, test_libri_last,
        ),
        eval_streaming_ridge(
            f"q35_LibriOnly_N{r35_lo_full['n_utts']}_full5120_perdim", q35, 3, r35_lo_full, "per_dim_std",
            test_qa_items, test_qa_mid, test_qa_last,
            test_libri_texts, test_libri_mid, test_libri_last,
            save_samples=True,
        ),
    ]
    final_results["qwen35_shuffled"] = eval_streaming_ridge(
        f"q35_SHUFFLED_N{solved_milestones[max_m]['actual_n']}", q35, 3, solved_milestones[max_m]["q35_full"], "l2_norm",
        test_qa_items, test_qa_mid, test_qa_last,
        test_libri_texts, test_libri_mid, test_libri_last,
        shuffled=True,
    )

    print("\n--- Qwen3-4B (L=6 FA) Scaling Curve ---", flush=True)
    for m_n in sorted_ms:
        pack = solved_milestones[m_n]
        for feat_tag, r_key in (("last1280", "q3_last"), ("full5120", "q3_full")):
            for sm in ("l2_norm", "per_dim_std"):
                rec = eval_streaming_ridge(
                    f"q3_N{pack['actual_n']}_{feat_tag}_{sm}", q3, 6, pack[r_key], sm,
                    test_qa_items, test_qa_mid, test_qa_last,
                    test_libri_texts, test_libri_mid, test_libri_last,
                    save_samples=(m_n == max_m and sm == "per_dim_std"),
                )
                rec["feat_tag"] = feat_tag
                rec["n_speakers"] = pack["n_speakers"]
                rec["stream_sec"] = pack["stream_sec"]
                final_results["qwen3_scaling"].append(rec)

    final_results["qwen3_libri_only"] = [
        eval_streaming_ridge(
            f"q3_LibriOnly_N{r3_lo_last['n_utts']}_last1280_perdim", q3, 6, r3_lo_last, "per_dim_std",
            test_qa_items, test_qa_mid, test_qa_last,
            test_libri_texts, test_libri_mid, test_libri_last,
        ),
        eval_streaming_ridge(
            f"q3_LibriOnly_N{r3_lo_full['n_utts']}_full5120_perdim", q3, 6, r3_lo_full, "per_dim_std",
            test_qa_items, test_qa_mid, test_qa_last,
            test_libri_texts, test_libri_mid, test_libri_last,
        ),
    ]
    final_results["qwen3_shuffled"] = eval_streaming_ridge(
        f"q3_SHUFFLED_N{solved_milestones[max_m]['actual_n']}", q3, 6, solved_milestones[max_m]["q3_full"], "l2_norm",
        test_qa_items, test_qa_mid, test_qa_last,
        test_libri_texts, test_libri_mid, test_libri_last,
        shuffled=True,
    )

    final_results["total_sec"] = round(time.monotonic() - t_all, 1)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(final_results, indent=2), encoding="utf-8")
    print(f"\n=== DONE Step 1B! Saved -> {out_path} ({final_results['total_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
