"""Extract and cache frozen `openai/whisper-small.en` multi-layer (L8 + L12) encoder features
for our Zero-Gradient Mid-Layer Ridge Scaling Experiment:
  1. `fit_tts` (280 diverse QA/declarative Kokoro TTS clips — exact match to exp_l5_ridge_audio)
  2. `fit_libri` (up to 3,200 real multi-speaker human English clips from LibriSpeech dev-clean train + test-clean)
  3. `test_qa_int` (40 held-out spoken QA + Intent Kokoro TTS clips — ZERO overlap with fit)
  4. `test_libri_unseen` (50 real human clips from 6 strictly held-out dev-clean speakers)

Whisper's text decoder is deleted immediately and NEVER called.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch

from data.generate_synthetic_bargein import TTSBackend
from exp_l5_ridge_audio import HELD_OUT_INTENTS, HELD_OUT_QA, build_fit_sentences

SR = 16000


def load_librispeech_splits(max_train: int = 3200, max_val: int = 50) -> Tuple[List[Tuple[np.ndarray, str, str]], List[Tuple[np.ndarray, str, str]]]:
    """Load LibriSpeech `dev-clean` (strictly speaker-split: 34 train + 6 unseen val) + `test-clean` (40 extra train speakers)."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi()
    repo_files = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
    val_parquets = sorted([f for f in repo_files if "clean/validation" in f and f.endswith(".parquet")])
    test_parquets = sorted([f for f in repo_files if "clean/test" in f and f.endswith(".parquet")])
    print(f"[LibriSpeech] Found {len(val_parquets)} dev-clean + {len(test_parquets)} test-clean parquets.", flush=True)

    def _read_parquets(pq_list: List[str], min_dur: float = 1.0, max_dur: float = 8.0) -> Dict[str, List[Tuple[np.ndarray, str, str]]]:
        by_spk: Dict[str, List[Tuple[np.ndarray, str, str]]] = {}
        for pq_name in pq_list:
            local_pq = hf_hub_download(repo_id="openslr/librispeech_asr", filename=pq_name, repo_type="dataset")
            table = pq.ParquetFile(local_pq).read(columns=["audio", "text", "speaker_id"])
            for aud, txt, spk in zip(table["audio"].to_pylist(), table["text"].to_pylist(), table["speaker_id"].to_pylist()):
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
                    by_spk.setdefault(str(spk), []).append((w, clean_txt, str(spk)))
        return by_spk

    dev_by_spk = _read_parquets(val_parquets)
    dev_spks = sorted(dev_by_spk.keys())
    rng = random.Random(42)
    rng.shuffle(dev_spks)
    val_spks = set(dev_spks[:6])  # Exact same 6 unseen speakers as eval_snr_cliff.py

    train_items: List[Tuple[np.ndarray, str, str]] = []
    val_items: List[Tuple[np.ndarray, str, str]] = []
    for spk in dev_spks:
        if spk in val_spks:
            val_items.extend(dev_by_spk[spk])
        else:
            train_items.extend(dev_by_spk[spk])

    # Add test-clean speakers (completely disjoint from dev-clean speakers) for scaling up to 3,200+ clips
    if test_parquets and len(train_items) < max_train:
        test_by_spk = _read_parquets(test_parquets)
        for spk, items in test_by_spk.items():
            if spk not in val_spks:
                train_items.extend(items)

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    train_items = train_items[:max_train]
    # Pick concise 1.5s-5.0s unseen-speaker utterances for clean repeat evaluation
    val_short = [x for x in val_items if 1.5 <= (len(x[0]) / SR) <= 5.0]
    val_items = (val_short if len(val_short) >= max_val else val_items)[:max_val]

    print(
        f"[LibriSpeech] Ready: {len(train_items)} train clips ({len({x[2] for x in train_items})} speakers) | "
        f"{len(val_items)} unseen-speaker test clips ({len({x[2] for x in val_items})} speakers).",
        flush=True,
    )
    return train_items, val_items


def extract_whisper_small_multilayer(
    wavs: List[np.ndarray],
    fe: Any,
    encoder: Any,
    device: str,
    batch_size: int = 16,
    tag: str = "clips",
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Extract L8 and L12 (final) hidden states from frozen Whisper-small.en encoder, stored as float16."""
    l8_list: List[np.ndarray] = []
    l12_list: List[np.ndarray] = []
    t0 = time.monotonic()

    for start in range(0, len(wavs), batch_size):
        batch = wavs[start : start + batch_size]
        nframes = [max(4, min(1500, int(math.ceil(len(w) / 320.0)))) for w in batch]
        inputs = fe(batch, sampling_rate=SR, return_tensors="pt")
        mel = inputs.input_features.to(device=device, dtype=torch.float16 if device == "mps" else torch.float32)
        with torch.no_grad():
            out = encoder(mel, output_hidden_states=True)
            # hidden_states has length 13: [emb, layer1, ..., layer12]
            hs8 = out.hidden_states[8].cpu().numpy().astype(np.float16)
            hs12 = out.last_hidden_state.cpu().numpy().astype(np.float16)
        for i, nf in enumerate(nframes):
            l8_list.append(hs8[i, :nf, :])
            l12_list.append(hs12[i, :nf, :])
        done = min(len(wavs), start + batch_size)
        if done % 400 == 0 or done == len(wavs):
            print(f"  [Whisper-small.en {tag}] {done}/{len(wavs)} ({time.monotonic() - t0:.1f}s)", flush=True)

    return l8_list, l12_list


def main() -> None:
    out_dir = Path("artifacts/ridge_scale_exp")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "whisper_small_multilayer.npz"
    if cache_path.exists():
        print(f"[Cache] Already exists: {cache_path}")
        return

    t_all = time.monotonic()
    fit_tts_texts = build_fit_sentences()
    test_items = HELD_OUT_QA + HELD_OUT_INTENTS
    test_qa_texts = [item["spoken"] for item in test_items]

    # 1. Synthesize TTS wavs (same exact voice alternation as exp_l5_ridge_audio)
    print(f"[1/3] Synthesizing {len(fit_tts_texts)} fit TTS + {len(test_qa_texts)} test QA/Intent clips...", flush=True)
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

    # 2. Load real human LibriSpeech clips
    print("[2/3] Loading real multi-speaker LibriSpeech clips...", flush=True)
    libri_train, libri_val = load_librispeech_splits(max_train=3200, max_val=50)
    fit_libri_wavs = [x[0] for x in libri_train]
    fit_libri_texts = [x[1] for x in libri_train]
    test_libri_wavs = [x[0] for x in libri_val]
    test_libri_texts = [x[1] for x in libri_val]

    # 3. Extract Whisper-small.en L8 + L12 encoder features on MPS FP16
    print("[3/3] Loading frozen openai/whisper-small.en encoder on MPS FP16...", flush=True)
    from transformers import WhisperFeatureExtractor, WhisperModel

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small.en")
    w_model = WhisperModel.from_pretrained("openai/whisper-small.en")
    encoder = w_model.encoder.to(device=device, dtype=torch.float16 if device == "mps" else torch.float32).eval()
    del w_model

    fit_tts_l8, fit_tts_l12 = extract_whisper_small_multilayer(fit_tts_wavs, fe, encoder, device, tag="fit_tts")
    test_qa_l8, test_qa_l12 = extract_whisper_small_multilayer(test_qa_wavs, fe, encoder, device, tag="test_qa")
    fit_libri_l8, fit_libri_l12 = extract_whisper_small_multilayer(fit_libri_wavs, fe, encoder, device, tag="fit_libri")
    test_libri_l8, test_libri_l12 = extract_whisper_small_multilayer(test_libri_wavs, fe, encoder, device, tag="test_libri")

    np.savez_compressed(
        cache_path,
        fit_tts_texts=np.array(fit_tts_texts, dtype=object),
        fit_tts_l8=np.array(fit_tts_l8, dtype=object),
        fit_tts_l12=np.array(fit_tts_l12, dtype=object),
        fit_libri_texts=np.array(fit_libri_texts, dtype=object),
        fit_libri_l8=np.array(fit_libri_l8, dtype=object),
        fit_libri_l12=np.array(fit_libri_l12, dtype=object),
        test_qa_texts=np.array(test_qa_texts, dtype=object),
        test_qa_l8=np.array(test_qa_l8, dtype=object),
        test_qa_l12=np.array(test_qa_l12, dtype=object),
        test_libri_texts=np.array(test_libri_texts, dtype=object),
        test_libri_l8=np.array(test_libri_l8, dtype=object),
        test_libri_l12=np.array(test_libri_l12, dtype=object),
    )
    print(f"\n[Done] Saved {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t_all:.1f}s!")


if __name__ == "__main__":
    main()
