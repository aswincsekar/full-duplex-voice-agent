"""Extract frozen continuous 12.5 Hz speech encoder features (Whisper or Mimi pre-quantizer)
and build Option B full-duplex targets (12.5 Hz text + <STOP> barge-in tokens + speaking state).

Also extracts approximate user-channel token targets per frame so `train_option_b.py`
can perform closed-form Ridge regression warm-start of the AudioProjector directly into
the frozen LLM's text embedding space before gradient training.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
from transformers import AutoConfig, AutoFeatureExtractor, AutoTokenizer, MimiModel, WhisperModel

from data.tokenize_mimi import align_text_to_frames, extract_word_timestamps_whisper
from eval_bargein import compute_frame_rms_dbfs

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
SAMPLES_PER_FRAME = int(SAMPLE_RATE / FRAME_RATE)  # 1920


class FrozenSpeechEncoder:
    """Unified wrapper producing continuous 12.5 Hz features [T, d_enc] from 24 kHz mono audio."""

    def __init__(self, encoder_type: str, model_id: str, device: torch.device) -> None:
        self.encoder_type = encoder_type
        self.model_id = model_id
        self.device = device

        if encoder_type == "whisper":
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
            full_whisper = WhisperModel.from_pretrained(model_id)
            self.encoder = full_whisper.encoder.eval().to(device)
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.d_enc = int(full_whisper.config.d_model)
        elif encoder_type == "mimi_continuous":
            self.mimi = MimiModel.from_pretrained(model_id).eval().to(device)
            for p in self.mimi.parameters():
                p.requires_grad_(False)
            self.d_enc = int(self.mimi.config.hidden_size)
        else:
            raise ValueError(f"Unsupported encoder_type: {encoder_type}")

        print(f"[FrozenSpeechEncoder] Loaded {encoder_type} ({model_id}) d_enc={self.d_enc} on {device}")

    @torch.no_grad()
    def extract(self, mono_wav_24k: np.ndarray) -> torch.Tensor:
        """Return continuous 12.5 Hz features [T, d_enc] on CPU (float32)."""
        assert mono_wav_24k.ndim == 1
        target_frames = max(1, len(mono_wav_24k) // SAMPLES_PER_FRAME)

        if self.encoder_type == "whisper":
            return self._extract_whisper(mono_wav_24k, target_frames=target_frames)
        return self._extract_mimi_continuous(mono_wav_24k, target_frames=target_frames)

    @torch.no_grad()
    def _extract_whisper(self, mono_wav_24k: np.ndarray, target_frames: int) -> torch.Tensor:
        wav_t = torch.from_numpy(mono_wav_24k).float().unsqueeze(0)
        wav_16k = torchaudio.functional.resample(wav_t, SAMPLE_RATE, 16000).squeeze(0).numpy()

        chunk_samples_16k = 30 * 16000  # Whisper native 30s chunk
        feats_chunks: List[torch.Tensor] = []

        for start in range(0, max(1, len(wav_16k)), chunk_samples_16k):
            chunk = wav_16k[start : start + chunk_samples_16k]
            valid_50hz = max(1, int(math.ceil(len(chunk) / 320.0)))  # 20 ms per Whisper encoder frame
            inputs = self.feature_extractor(
                chunk,
                sampling_rate=16000,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(self.device)
            enc_out = self.encoder(input_features).last_hidden_state[0]  # [1500, d_enc]
            feats_chunks.append(enc_out[:valid_50hz].cpu().float())

        feats_50hz = torch.cat(feats_chunks, dim=0)  # [T_50, d_enc]

        # Mean-pool 4x: 50 Hz -> 12.5 Hz (80 ms per frame)
        needed_50hz = target_frames * 4
        if feats_50hz.shape[0] < needed_50hz:
            pad = feats_50hz[-1:].expand(needed_50hz - feats_50hz.shape[0], -1)
            feats_50hz = torch.cat([feats_50hz, pad], dim=0)
        feats_50hz = feats_50hz[:needed_50hz]
        feats_12_5hz = feats_50hz.view(target_frames, 4, self.d_enc).mean(dim=1)
        assert feats_12_5hz.shape == (target_frames, self.d_enc)
        return feats_12_5hz

    @torch.no_grad()
    def _extract_mimi_continuous(self, mono_wav_24k: np.ndarray, target_frames: int) -> torch.Tensor:
        wav_tensor = torch.from_numpy(mono_wav_24k).float().unsqueeze(0).unsqueeze(0).to(self.device)
        embeddings = self.mimi.encoder(wav_tensor)
        if getattr(self.mimi, "encoder_transformer", None) is not None:
            enc_trans_out = self.mimi.encoder_transformer(embeddings.transpose(1, 2))
            embeddings = (enc_trans_out[0] if isinstance(enc_trans_out, tuple) else enc_trans_out).transpose(1, 2)
        if getattr(self.mimi, "downsample", None) is not None:
            embeddings = self.mimi.downsample(embeddings)
        feats = embeddings[0].transpose(0, 1).contiguous().cpu().float()  # [T, d_enc]
        if feats.shape[0] < target_frames:
            pad = feats[-1:].expand(target_frames - feats.shape[0], -1)
            feats = torch.cat([feats, pad], dim=0)
        feats = feats[:target_frames]
        assert feats.shape == (target_frames, self.d_enc)
        return feats


def build_duplex_targets_and_state(
    asst_wav: np.ndarray,
    asst_words: List[Dict[str, Any]],
    barge_in_frames: List[int],
    num_frames: int,
    tokenizer: Any,
    text_pad_id: int,
    text_stop_id: int,
    stop_trigger_delay_frames: int = 2,
    frame_rate: float = FRAME_RATE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 12.5 Hz assistant text target (with explicit <STOP> barge-in triggers) and speaking state.

    Returns:
        asst_text:           [T] int32 (LLM tokens, text_pad_id, and text_stop_id on barge-in)
        asst_speaking_state: [T] int8  (1 while assistant audio is active, 0 when silent)
    """
    asst_text = align_text_to_frames(
        words=asst_words,
        num_frames=num_frames,
        tokenizer=tokenizer,
        text_pad_id=text_pad_id,
        frame_rate=frame_rate,
        lookahead_frames=1,
    )

    frame_db = compute_frame_rms_dbfs(asst_wav, SAMPLES_PER_FRAME)
    if len(frame_db) < num_frames:
        frame_db = np.pad(frame_db, (0, num_frames - len(frame_db)), constant_values=-100.0)
    frame_db = frame_db[:num_frames]
    asst_speaking_state = torch.from_numpy((frame_db > -38.0).astype(np.int8))

    # Place <STOP> token `stop_trigger_delay_frames` (default 2 frames = 160 ms) after each barge-in
    # when the assistant was speaking at/just before the barge-in frame.
    for bi_frame in barge_in_frames:
        stop_f = min(num_frames - 1, max(0, int(bi_frame) + int(stop_trigger_delay_frames)))
        # Verify assistant was speaking right around barge-in
        check_lo = max(0, bi_frame - 3)
        check_hi = min(num_frames, bi_frame + 2)
        if asst_speaking_state[check_lo:check_hi].sum().item() > 0:
            asst_text[stop_f] = int(text_stop_id)
            # Ensure a clean post-stop silence gap of 2 frames if any stale pre-barge-in subword lingered
            for clear_f in range(stop_f + 1, min(num_frames, stop_f + 3)):
                if asst_speaking_state[clear_f].item() == 0:
                    asst_text[clear_f] = int(text_pad_id)

    assert asst_text.shape == (num_frames,)
    assert asst_speaking_state.shape == (num_frames,)
    return asst_text, asst_speaking_state


def build_user_ridge_targets(
    user_wav: np.ndarray,
    user_words: List[Dict[str, Any]],
    num_frames: int,
    tokenizer: Any,
    text_pad_id: int,
    frame_rate: float = FRAME_RATE,
) -> torch.Tensor:
    """Build frame-aligned user text token IDs for optional closed-form Ridge projector warm-start."""
    if not user_words:
        return torch.full((num_frames,), text_pad_id, dtype=torch.int32)
    return align_text_to_frames(
        words=user_words,
        num_frames=num_frames,
        tokenizer=tokenizer,
        text_pad_id=text_pad_id,
        frame_rate=frame_rate,
        lookahead_frames=0,
    )


def extract_dataset_features(
    config_path: str,
    manifest_path: Optional[str] = None,
    shard_dir: Optional[str] = None,
    aligner: str = "auto",
    whisper_align_size: str = "base.en",
    device_str: str = "auto",
    clips_per_shard: int = 32,
) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    enc_cfg = cfg["encoder"]
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]

    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    manifest_file = Path(manifest_path or (Path(data_cfg["raw_audio_dir"]) / "metadata.json"))
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    out_dir = Path(shard_dir or data_cfg["feature_shard_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone_name = str(model_cfg["backbone_name"])
    backbone_cfg = AutoConfig.from_pretrained(backbone_name)
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    base_vocab = int(backbone_cfg.vocab_size)
    text_pad_id = base_vocab
    text_bos_id = base_vocab + 1
    text_stop_id = base_vocab + 2
    total_vocab_size = base_vocab + 3

    encoder = FrozenSpeechEncoder(
        encoder_type=str(enc_cfg.get("type", "whisper")),
        model_id=str(enc_cfg.get("model_id", "openai/whisper-base.en")),
        device=device,
    )

    # Optional faster-whisper aligner for both assistant & user word timestamps
    whisper_aligner = None
    if aligner in ("auto", "whisper") and not (
        manifest.get("tts_engine") == "synthetic" and aligner == "auto"
    ):
        try:
            from faster_whisper import WhisperModel as FasterWhisperModel  # type: ignore

            compute_type = "float16" if device.type == "cuda" else "int8"
            w_dev = "cuda" if device.type == "cuda" else "cpu"
            whisper_aligner = FasterWhisperModel(
                whisper_align_size, device=w_dev, compute_type=compute_type
            )
            print(f"[extract_encoder_features] Using faster-whisper ({whisper_align_size}) for word alignment.")
        except Exception as exc:
            if aligner == "whisper":
                raise
            print(f"[extract_encoder_features] faster-whisper unavailable ({exc}); using metadata timings.")

    stop_delay = int(data_cfg.get("stop_trigger_delay_frames", 2))
    split_records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}

    clips = manifest["clips"]
    for idx, clip in enumerate(clips):
        wav_path = Path(clip["wav_path"])
        stereo, sr = sf.read(str(wav_path), dtype="float32")
        assert stereo.ndim == 2 and stereo.shape[1] == 2
        if sr != SAMPLE_RATE:
            stereo = torchaudio.functional.resample(
                torch.from_numpy(stereo.T), sr, SAMPLE_RATE
            ).T.numpy().astype(np.float32)

        user_wav = stereo[:, 0]
        asst_wav = stereo[:, 1]

        user_feats = encoder.extract(user_wav)  # [T, d_enc]
        T = int(user_feats.shape[0])

        if whisper_aligner is not None:
            asst_words = extract_word_timestamps_whisper(whisper_aligner, asst_wav, SAMPLE_RATE)
            if not asst_words:
                asst_words = clip.get("assistant_words", [])
            user_words = extract_word_timestamps_whisper(whisper_aligner, user_wav, SAMPLE_RATE)
        else:
            asst_words = clip.get("assistant_words", [])
            user_words = []

        asst_text, asst_speaking_state = build_duplex_targets_and_state(
            asst_wav=asst_wav,
            asst_words=asst_words,
            barge_in_frames=clip.get("barge_in_frames", []),
            num_frames=T,
            tokenizer=tokenizer,
            text_pad_id=text_pad_id,
            text_stop_id=text_stop_id,
            stop_trigger_delay_frames=stop_delay,
            frame_rate=FRAME_RATE,
        )
        user_text = build_user_ridge_targets(
            user_wav=user_wav,
            user_words=user_words,
            num_frames=T,
            tokenizer=tokenizer,
            text_pad_id=text_pad_id,
            frame_rate=FRAME_RATE,
        )

        n_stop = int((asst_text == text_stop_id).sum().item())
        n_tok = int(((asst_text != text_pad_id) & (asst_text != text_stop_id)).sum().item())

        record = {
            "clip_id": clip["clip_id"],
            "split": clip["split"],
            "wav_path": str(wav_path),
            "num_frames": T,
            "user_feats": user_feats.to(torch.float16),
            "asst_text": asst_text,
            "asst_speaking_state": asst_speaking_state,
            "user_text": user_text,
            "barge_in_times_sec": clip.get("barge_in_times_sec", []),
            "barge_in_frames": clip.get("barge_in_frames", []),
        }
        split_records.setdefault(clip["split"], []).append(record)
        print(
            f"[{idx + 1:02d}/{len(clips)}] {clip['clip_id']} ({clip['split']}) "
            f"frames={T} ({T / FRAME_RATE:.1f}s) text_toks={n_tok} stop_toks={n_stop}"
        )

    shard_files: Dict[str, List[str]] = {"train": [], "val": []}
    for split, recs in split_records.items():
        if not recs:
            continue
        for s_idx in range(0, len(recs), clips_per_shard):
            chunk = recs[s_idx : s_idx + clips_per_shard]
            shard_path = out_dir / f"{split}_shard_{s_idx // clips_per_shard:03d}.pt"
            payload = {
                "split": split,
                "backbone_name": backbone_name,
                "encoder_type": encoder.encoder_type,
                "encoder_model_id": encoder.model_id,
                "d_enc": encoder.d_enc,
                "frame_rate": FRAME_RATE,
                "base_vocab_size": base_vocab,
                "text_pad_id": text_pad_id,
                "text_bos_id": text_bos_id,
                "text_stop_id": text_stop_id,
                "total_vocab_size": total_vocab_size,
                "clips": chunk,
            }
            torch.save(payload, shard_path)
            shard_files[split].append(str(shard_path.resolve()))

    manifest_out = {
        "backbone_name": backbone_name,
        "encoder_type": encoder.encoder_type,
        "encoder_model_id": encoder.model_id,
        "d_enc": encoder.d_enc,
        "base_vocab_size": base_vocab,
        "text_pad_id": text_pad_id,
        "text_bos_id": text_bos_id,
        "text_stop_id": text_stop_id,
        "total_vocab_size": total_vocab_size,
        "shards": shard_files,
    }
    out_manifest = out_dir / "shard_manifest.json"
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest_out, f, indent=2)

    print(f"\nOption B feature extraction complete! Shards saved to {out_dir}")
    return out_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 12.5 Hz continuous encoder features for Option B.")
    parser.add_argument("--config", type=str, default="configs/option_b_encoder_llm.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--shard_dir", type=str, default=None)
    parser.add_argument("--aligner", type=str, default="auto", choices=["auto", "whisper", "metadata"])
    parser.add_argument("--whisper_align_size", type=str, default="base.en")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--clips_per_shard", type=int, default=32)
    args = parser.parse_args()

    extract_dataset_features(
        config_path=args.config,
        manifest_path=args.manifest,
        shard_dir=args.shard_dir,
        aligner=args.aligner,
        whisper_align_size=args.whisper_align_size,
        device_str=args.device,
        clips_per_shard=args.clips_per_shard,
    )


if __name__ == "__main__":
    main()
