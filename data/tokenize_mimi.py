"""Tokenize 24 kHz stereo barge-in WAVs with frozen kyutai/mimi (4 RVQ codebooks)
and align assistant inner-monologue text tokens 1 frame ahead of audio onset.

Outputs compact .pt shards for train and val splits.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
from transformers import AutoConfig, AutoTokenizer, MimiModel


def load_frozen_mimi(mimi_model_id: str, device: torch.device) -> MimiModel:
    """Load kyutai/mimi in eval mode with all parameters strictly frozen."""
    mimi = MimiModel.from_pretrained(mimi_model_id)
    mimi.eval()
    for p in mimi.parameters():
        p.requires_grad_(False)
    mimi.to(device)
    return mimi


@torch.no_grad()
def encode_channel_mimi(
    mimi: MimiModel,
    mono_wav: np.ndarray,
    num_codebooks: int,
    device: torch.device,
) -> torch.Tensor:
    """Encode a 24 kHz mono float32 waveform into discrete Mimi tokens [T, num_codebooks]."""
    assert mono_wav.ndim == 1, f"Expected mono 1D waveform, got shape {mono_wav.shape}"
    wav_tensor = torch.from_numpy(mono_wav).float().unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, N]
    enc_out = mimi.encode(wav_tensor, num_quantizers=num_codebooks)
    codes = enc_out.audio_codes if hasattr(enc_out, "audio_codes") else enc_out[0]
    # codes: [1, Q, T] -> [T, Q]
    assert codes.ndim == 3 and codes.shape[1] == num_codebooks, (
        f"Unexpected Mimi codes shape: {tuple(codes.shape)}"
    )
    return codes[0].transpose(0, 1).contiguous().cpu()


def extract_word_timestamps_whisper(
    whisper_model: Any,
    asst_wav: np.ndarray,
    sample_rate: int,
) -> List[Dict[str, Any]]:
    """Run faster-whisper with word-level timestamps on the assistant mono channel."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        sf.write(tmp.name, asst_wav, sample_rate, subtype="PCM_16")
        segments, _ = whisper_model.transcribe(
            tmp.name,
            language="en",
            word_timestamps=True,
            vad_filter=True,
        )
        words: List[Dict[str, Any]] = []
        for seg in segments:
            if not seg.words:
                continue
            for w in seg.words:
                text = (w.word or "").strip()
                if text:
                    words.append(
                        {
                            "word": text,
                            "start": float(w.start),
                            "end": float(w.end),
                        }
                    )
        return words


def align_text_to_frames(
    words: List[Dict[str, Any]],
    num_frames: int,
    tokenizer: Any,
    text_pad_id: int,
    frame_rate: float = 12.5,
    lookahead_frames: int = 1,
) -> torch.Tensor:
    """Map word-level timestamps onto exact 80 ms frames, shifted `lookahead_frames` ahead.

    Non-onset frames are filled with `text_pad_id`. Multi-subword words occupy
    consecutive frames starting at `max(0, round(start * frame_rate) - lookahead_frames)`
    without overwriting the onset of a subsequent word.
    """
    text_stream = torch.full((num_frames,), text_pad_id, dtype=torch.int32)
    if not words:
        return text_stream

    # Sort words chronologically and compute target onset frames
    sorted_words = sorted(words, key=lambda item: float(item["start"]))
    onsets = [
        min(num_frames - 1, max(0, int(round(float(w["start"]) * frame_rate)) - lookahead_frames))
        for w in sorted_words
    ]

    for idx, (w_entry, onset_f) in enumerate(zip(sorted_words, onsets)):
        raw_word = str(w_entry["word"]).strip()
        if not raw_word:
            continue
        # Prefix leading space after first word so BPE subword IDs match natural LLM text
        piece = raw_word if idx == 0 else f" {raw_word}"
        tok_ids = tokenizer.encode(piece, add_special_tokens=False)
        if not tok_ids:
            continue

        next_onset = onsets[idx + 1] if (idx + 1) < len(onsets) else num_frames
        # Allow at least 1 frame (onset_f) even if two words land on the same 80 ms bin
        max_end = max(onset_f + 1, min(num_frames, next_onset))

        cursor = onset_f
        for tid in tok_ids:
            if cursor >= max_end or cursor >= num_frames:
                break
            # If the exact onset bin was already filled by an earlier colliding word, advance by 1
            while cursor < num_frames and text_stream[cursor].item() != text_pad_id and cursor < max_end:
                cursor += 1
            if cursor >= num_frames:
                break
            text_stream[cursor] = int(tid)
            cursor += 1

    return text_stream


def tokenize_dataset(
    config_path: str,
    manifest_path: Optional[str] = None,
    shard_dir: Optional[str] = None,
    aligner: str = "auto",
    whisper_size: str = "base.en",
    device_str: str = "auto",
    clips_per_shard: int = 32,
) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    audio_cfg = cfg["audio"]
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]

    target_sr = int(audio_cfg.get("sample_rate", 24000))
    frame_rate = float(audio_cfg.get("frame_rate", 12.5))
    num_codebooks = int(audio_cfg.get("num_codebooks", 4))
    mimi_model_id = str(audio_cfg.get("mimi_model_id", "kyutai/mimi"))
    backbone_name = str(model_cfg["backbone_name"])

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    manifest_file = Path(manifest_path or (Path(data_cfg["raw_audio_dir"]) / "metadata.json"))
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    out_dir = Path(shard_dir or data_cfg["shard_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[tokenize_mimi] Loading tokenizer & config for {backbone_name}...")
    backbone_cfg = AutoConfig.from_pretrained(backbone_name)
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    base_vocab = int(backbone_cfg.vocab_size)
    text_pad_id = base_vocab
    text_bos_id = base_vocab + 1
    text_vocab_size = base_vocab + 2

    print(f"[tokenize_mimi] Loading frozen Mimi codec ({mimi_model_id}) on {device}...")
    mimi = load_frozen_mimi(mimi_model_id, device=device)

    # Resolve word aligner
    whisper_model = None
    use_whisper = False
    if aligner in ("auto", "whisper"):
        if manifest.get("tts_engine") == "synthetic" and aligner == "auto":
            print("[tokenize_mimi] Synthetic audio detected; using metadata word timings.")
        else:
            try:
                from faster_whisper import WhisperModel  # type: ignore

                compute_type = "float16" if device.type == "cuda" else "int8"
                whisper_device = "cuda" if device.type == "cuda" else "cpu"
                whisper_model = WhisperModel(
                    whisper_size, device=whisper_device, compute_type=compute_type
                )
                use_whisper = True
                print(f"[tokenize_mimi] Using faster-whisper ({whisper_size}) for word-level alignment.")
            except Exception as exc:
                if aligner == "whisper":
                    raise RuntimeError(f"Requested --aligner whisper but failed to load: {exc}") from exc
                print(f"[tokenize_mimi] faster-whisper unavailable ({exc}); falling back to metadata timings.")

    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}

    clips = manifest["clips"]
    for idx, clip in enumerate(clips):
        wav_path = Path(clip["wav_path"])
        audio, sr = sf.read(str(wav_path), dtype="float32")
        assert audio.ndim == 2 and audio.shape[1] == 2, (
            f"Expected stereo [N, 2] WAV at {wav_path}, got {audio.shape}"
        )
        if sr != target_sr:
            wav_t = torch.from_numpy(audio.T)
            wav_t = torchaudio.functional.resample(wav_t, sr, target_sr)
            audio = wav_t.T.numpy().astype(np.float32)

        user_wav = audio[:, 0]
        asst_wav = audio[:, 1]

        user_codes = encode_channel_mimi(mimi, user_wav, num_codebooks=num_codebooks, device=device)
        asst_codes = encode_channel_mimi(mimi, asst_wav, num_codebooks=num_codebooks, device=device)

        T = min(user_codes.shape[0], asst_codes.shape[0])
        user_codes = user_codes[:T].to(torch.int16)
        asst_codes = asst_codes[:T].to(torch.int16)
        assert user_codes.shape == (T, num_codebooks)
        assert asst_codes.shape == (T, num_codebooks)

        if use_whisper and whisper_model is not None:
            words = extract_word_timestamps_whisper(whisper_model, asst_wav, sample_rate=target_sr)
            if not words:
                words = clip.get("assistant_words", [])
        else:
            words = clip.get("assistant_words", [])

        asst_text = align_text_to_frames(
            words=words,
            num_frames=T,
            tokenizer=tokenizer,
            text_pad_id=text_pad_id,
            frame_rate=frame_rate,
            lookahead_frames=1,
        )
        assert asst_text.shape == (T,)

        non_pad = int((asst_text != text_pad_id).sum().item())
        record = {
            "clip_id": clip["clip_id"],
            "split": clip["split"],
            "wav_path": str(wav_path),
            "num_frames": T,
            "user_codes": user_codes,
            "asst_codes": asst_codes,
            "asst_text": asst_text,
            "barge_in_times_sec": clip.get("barge_in_times_sec", []),
            "barge_in_frames": clip.get("barge_in_frames", []),
            "assistant_stop_frames": clip.get("assistant_stop_frames", None),
        }
        split_records.setdefault(clip["split"], []).append(record)
        print(
            f"[{idx + 1:02d}/{len(clips)}] {clip['clip_id']} ({clip['split']}) "
            f"frames={T} ({T / frame_rate:.1f}s) text_tokens={non_pad}"
        )

    # Write shards per split
    shard_files: Dict[str, List[str]] = {"train": [], "val": []}
    for split, recs in split_records.items():
        if not recs:
            continue
        for shard_idx in range(0, len(recs), clips_per_shard):
            chunk = recs[shard_idx : shard_idx + clips_per_shard]
            shard_path = out_dir / f"{split}_shard_{shard_idx // clips_per_shard:03d}.pt"
            payload = {
                "split": split,
                "backbone_name": backbone_name,
                "mimi_model_id": mimi_model_id,
                "sample_rate": target_sr,
                "frame_rate": frame_rate,
                "num_codebooks": num_codebooks,
                "audio_vocab_size": int(audio_cfg.get("audio_vocab_size", 2048)),
                "text_pad_id": text_pad_id,
                "text_bos_id": text_bos_id,
                "text_vocab_size": text_vocab_size,
                "clips": chunk,
            }
            torch.save(payload, shard_path)
            shard_files[split].append(str(shard_path.resolve()))

    shard_manifest = {
        "backbone_name": backbone_name,
        "mimi_model_id": mimi_model_id,
        "frame_rate": frame_rate,
        "num_codebooks": num_codebooks,
        "text_pad_id": text_pad_id,
        "text_bos_id": text_bos_id,
        "text_vocab_size": text_vocab_size,
        "shards": shard_files,
    }
    shard_manifest_path = out_dir / "shard_manifest.json"
    with open(shard_manifest_path, "w", encoding="utf-8") as f:
        json.dump(shard_manifest, f, indent=2)

    print(f"\nTokenization complete! Saved shards to {out_dir}")
    return shard_manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Tokenize stereo WAVs with frozen kyutai/mimi.")
    parser.add_argument("--config", type=str, default="configs/poc_150m.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--shard_dir", type=str, default=None)
    parser.add_argument(
        "--aligner",
        type=str,
        default="auto",
        choices=["auto", "whisper", "metadata"],
        help="Word-level timestamp aligner for inner-monologue assistant text.",
    )
    parser.add_argument("--whisper_size", type=str, default="base.en")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--clips_per_shard", type=int, default=32)
    args = parser.parse_args()

    tokenize_dataset(
        config_path=args.config,
        manifest_path=args.manifest,
        shard_dir=args.shard_dir,
        aligner=args.aligner,
        whisper_size=args.whisper_size,
        device_str=args.device,
        clips_per_shard=args.clips_per_shard,
    )


if __name__ == "__main__":
    main()
