"""Build Path B real-speech + duplex speaker-echo dataset (`artifacts/path_b_data/`).

Downloads OpenSLR LibriSpeech `dev-clean` (2,703 real multi-speaker human English clips across
40 speakers, ~337 MB) + frozen `openai/whisper-small.en` encoder (`768-d`, NO decoder!),
and extracts K=16 temporal chunk features for BOTH `mic_enc` and `asst_enc` across 4 tasks:

  1. Real-Speech Grounding (`real_speech`, ~1,600 train / 160 held-out-speaker val):
     - Real multi-speaker human voice (70% clean, 30% mixed with simulated MacBook speaker echo!)
     - Teaches the L4 projector crisp open-vocabulary English phonetics for arbitrary human voices!
  2. Neural Acoustic Echo Cancellation (`neural_aec_wait`, ~300 train / 40 val):
     - Silence / ambient noise + PURE speaker echo (`mic = room_echo(asst)` at 40..220 ms delay, -6..-22 dB)
     - Target: `<WAIT />` (teaches the model to ignore its own bare-speaker echo with zero DSP AEC!)
  3. Neural Turn-Taking / Incomplete Mid-Sentence (`incomplete_wait`, ~150 train / 20 val):
     - Truncated first 50-65% of a spoken utterance with no trailing pause -> `<WAIT />`
  4. Full-Duplex Backchannel (`<CONTINUE />`), Barge-In (`<STOP />`), Spoken QA, & Generic Meta-Tools:
     - Multi-speaker Kokoro voice-agent turns, backchannels, rapid pivots, and held-out 30 QA questions!

Usage:
  python -m data.build_path_b_dataset --max_libri 1800
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from data.generate_synthetic_bargein import TTSBackend
from exp_l5_ridge_audio import HELD_OUT_INTENTS, HELD_OUT_QA, build_fit_sentences, pool_to_k_bins

SR = 16000
K_SLOTS = 16

# Unified duplex audio-in system prompt (NO VAD, NO DSP AEC, NO transcripts!)
DUPLEX_AUDIO_SYSTEM_PROMPT = """You are a fast, natural full-duplex voice assistant listening directly to raw microphone audio (with speaker echo) alongside your own speaker output.
Respond concisely in natural spoken English (1 to 2 short sentences), using inline control and generic tool tags:
- Emit `<WAIT />` ONLY when you hear silence, room noise, your own speaker echo, or an incomplete mid-sentence fragment.
- Emit `<CONTINUE />` when the user gives a short backchannel ("uh-huh", "okay", "yeah") while you are speaking.
- Emit `<STOP />` followed immediately by your response when the user interrupts you mid-sentence.
- For external searches, weather, bookings, or deep research, use generic tags:
  <TOOL name="get_tools" args='{"query": "keywords"}' />
  <TOOL name="get_tool_detail" args='{"name": "tool_name"}' />
  <TOOL name="execute" args='{"name": "tool_name", "params": {...}, "replace_active": false}' />
  <TOOL name="cancel" args='{"task_id": "all"}' />"""

ASR_GROUNDING_SYSTEM_PROMPT = "Listen directly to the user's spoken audio and transcribe exactly what they said."
QA_AUDIO_SYSTEM_PROMPT = "Answer the user's spoken question concisely in one short sentence."

BACKCHANNEL_PHRASES = [
    "uh-huh",
    "yeah",
    "okay",
    "right",
    "got it",
    "mm-hmm",
    "sure",
    "yep",
    "I see",
    "makes sense",
]

ASSISTANT_SPOKEN_LINES = [
    "I can search freight load boards, check highway weather, run deep market analysis, or place a broker hold while we keep talking.",
    "LoneStar Freight has a flatbed load from Dallas to Atlanta paying 2,450 dollars for 781 miles, picking up tomorrow at 8 AM.",
    "ColdChain Express has a reefer load from Denver to Atlanta paying 3,820 dollars for 1,402 miles, picking up tomorrow at 6 AM.",
    "It looks clear around Denver at 48 degrees with light crosswinds through Kansas and dry roads all the way into Atlanta.",
    "Under federal rules, a commercial driver can drive up to eleven hours inside a fourteen-hour workday after ten hours off.",
    "Your deep market analysis is running on stage two of three right now, comparing diesel prices and broker margins.",
    "Sure thing, pulling up flatbed openings out of Chicago to Miami right now.",
    "I found two options for you tomorrow morning, both picking up before 9 AM with verified brokers.",
    "Midwest Direct has a dry van load from Chicago to Dallas for 2,600 dollars over 925 miles.",
    "No problem, I can run the load search and the highway weather forecast in parallel while we chat.",
]

VOICE_AGENT_TURNS: List[Tuple[str, str, str]] = [
    # (spoken_user_audio, target_when_idle, target_when_bargein)
    (
        "Can you find me a flatbed load from Dallas to Atlanta?",
        '<TOOL name="get_tools" args=\'{"query": "freight load"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "freight load"}\' />',
    ),
    (
        "Look for reefer loads from Denver to Atlanta.",
        '<TOOL name="get_tools" args=\'{"query": "freight load"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "freight load"}\' />',
    ),
    (
        "Check dry van loads going from Chicago to Miami.",
        '<TOOL name="get_tools" args=\'{"query": "freight load"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "freight load"}\' />',
    ),
    (
        "Check the weather along Interstate 70 from Denver to Atlanta.",
        '<TOOL name="get_tools" args=\'{"query": "weather route forecast"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "weather route forecast"}\' />',
    ),
    (
        "What is the weather in Chicago right now?",
        '<TOOL name="get_tools" args=\'{"query": "weather forecast"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "weather forecast"}\' />',
    ),
    (
        "What is the weather in Pune?",
        '<TOOL name="get_tools" args=\'{"query": "weather forecast"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "weather forecast"}\' />',
    ),
    (
        "What is the weather in Delhi?",
        '<TOOL name="get_tools" args=\'{"query": "weather forecast"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "weather forecast"}\' />',
    ),
    (
        "Run a deep market analysis for Denver to Atlanta reefers.",
        '<TOOL name="get_tools" args=\'{"query": "deep research market analysis"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "deep research market analysis"}\' />',
    ),
    (
        "Go ahead and put a hold on load LD-4821.",
        '<TOOL name="get_tools" args=\'{"query": "book hold load"}\' />',
        '<STOP /> <TOOL name="get_tools" args=\'{"query": "book hold load"}\' />',
    ),
    (
        "Wait, make that a reefer load instead of flatbed.",
        'Switching that search over to reefer loads. <TOOL name="execute" args=\'{"name": "find_loads", "params": {"equipment": "reefer"}, "replace_active": true}\' />',
        '<STOP /> Switching that search over to reefer loads. <TOOL name="execute" args=\'{"name": "find_loads", "params": {"equipment": "reefer"}, "replace_active": true}\' />',
    ),
    (
        "Sorry, change the city to Delhi instead.",
        'Checking the weather in Delhi instead. <TOOL name="execute" args=\'{"name": "check_weather", "params": {"route": "Delhi"}, "replace_active": true}\' />',
        '<STOP /> Checking the weather in Delhi instead. <TOOL name="execute" args=\'{"name": "check_weather", "params": {"route": "Delhi"}, "replace_active": true}\' />',
    ),
    (
        "Never mind, cancel that search.",
        '<TOOL name="cancel" args=\'{"task_id": "all"}\' /> Cancelled that for you. Anything else?',
        '<STOP /> <TOOL name="cancel" args=\'{"task_id": "all"}\' /> Cancelled that for you. Anything else?',
    ),
    (
        "Stop everything and cancel all tasks.",
        '<TOOL name="cancel" args=\'{"task_id": "all"}\' /> Stopped all running tasks.',
        '<STOP /> <TOOL name="cancel" args=\'{"task_id": "all"}\' /> Stopped all running tasks.',
    ),
    (
        "Hi, what can you do for me?",
        "I can search freight loads, check highway weather, run deep market analysis, or answer quick questions while we keep talking.",
        "<STOP /> I can search freight loads, check highway weather, run deep market analysis, or answer quick questions.",
    ),
    (
        "Tell me a quick joke.",
        "Parallel lines have so much in common, it's a shame they'll never meet.",
        "<STOP /> Why did the bicycle fall over? Because it was two tired.",
    ),
    (
        "Thanks, that is all I needed today.",
        "You're welcome! Have a great day.",
        "<STOP /> Anytime! Have a great day.",
    ),
    (
        "What time zone is Atlanta in?",
        "Atlanta is in Eastern Time, one hour ahead of Central.",
        "<STOP /> Atlanta is in Eastern Time, one hour ahead of Central.",
    ),
    (
        "How many hours can a truck driver legally drive in a day?",
        "Federal rules allow up to eleven hours of driving within a fourteen-hour workday.",
        "<STOP /> Federal rules allow up to eleven hours of driving within a fourteen-hour workday.",
    ),
]


def _resample_24k_to_16k(wav_24k: np.ndarray) -> np.ndarray:
    n_16k = max(320, int(round(len(wav_24k) * (SR / 24000.0))))
    return np.interp(
        np.linspace(0.0, 1.0, n_16k, dtype=np.float32),
        np.linspace(0.0, 1.0, len(wav_24k), dtype=np.float32),
        wav_24k,
    ).astype(np.float32)


def simulate_macbook_echo(asst_16k: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic random MacBook CoreAudio delay (40..220 ms), room IR, and gain (-6..-22 dB)."""
    delay_ms = rng.uniform(40.0, 220.0)
    delay_samp = int(round(delay_ms * SR / 1000.0))
    gain_db = rng.uniform(-22.0, -6.0)
    gain = 10.0 ** (gain_db / 20.0)

    # 3-tap decaying room impulse response
    ir_len = 320
    ir = np.zeros(ir_len, dtype=np.float32)
    ir[0] = 1.0
    ir[rng.randint(12, 40)] = rng.uniform(-0.45, 0.45)
    ir[rng.randint(50, 120)] = rng.uniform(-0.25, 0.25)
    ir[rng.randint(130, 260)] = rng.uniform(-0.12, 0.12)
    ir /= np.linalg.norm(ir) + 1e-8

    echo = np.convolve(asst_16k, ir)[: len(asst_16k)] * gain
    out = np.zeros_like(asst_16k, dtype=np.float32)
    if delay_samp < len(asst_16k):
        out[delay_samp:] = echo[: len(asst_16k) - delay_samp]
    # Add light room ambient floor (-55 to -42 dBFS)
    noise_amp = 10.0 ** (rng.uniform(-56.0, -44.0) / 20.0)
    out += np.random.default_rng(rng.randint(0, 10**9)).normal(0.0, noise_amp, size=len(out)).astype(np.float32)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def mix_same_length(a: np.ndarray, b: np.ndarray, b_offset_frac: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Align `a` (asst) and `b` (user) into equal-length clips up to 6s."""
    L = min(int(6.0 * SR), max(len(a), len(b)))
    a_out = np.zeros(L, dtype=np.float32)
    b_out = np.zeros(L, dtype=np.float32)
    a_out[: min(L, len(a))] = a[: min(L, len(a))]
    off = int(round(b_offset_frac * max(0, L - len(b))))
    take = min(len(b), L - off)
    if take > 0:
        b_out[off : off + take] = b[:take]
    return a_out, b_out


def download_and_list_librispeech(
    root_dir: Path, max_clips: int = 1400
) -> Tuple[List[Tuple[np.ndarray, str, str]], List[Tuple[np.ndarray, str, str]]]:
    """Download LibriSpeech `dev-clean` parquet from Hugging Face CDN (~15s!) and split strictly by SPEAKER ID."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    # Clean up any stalled OpenSLR partial tarball
    old_tgz = root_dir / "dev-clean.tar.gz"
    if old_tgz.exists():
        old_tgz.unlink(missing_ok=True)

    api = HfApi()
    repo_files = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
    val_parquets = sorted([f for f in repo_files if "clean/validation" in f and f.endswith(".parquet")])
    if not val_parquets:
        val_parquets = sorted([f for f in repo_files if "validation" in f and f.endswith(".parquet")])
    assert val_parquets, f"Could not find validation parquet in openslr/librispeech_asr: {repo_files[:10]}"

    by_speaker: Dict[str, List[Tuple[np.ndarray, str, str]]] = {}
    for pq_name in val_parquets:
        print(f"[LibriSpeech] Fetching {pq_name} from Hugging Face CDN...", flush=True)
        local_pq = hf_hub_download(repo_id="openslr/librispeech_asr", filename=pq_name, repo_type="dataset")
        table = pq.ParquetFile(local_pq).read(columns=["audio", "text", "speaker_id"])
        audios = table["audio"].to_pylist()
        texts = table["text"].to_pylist()
        spks = table["speaker_id"].to_pylist()

        for aud, txt, spk in zip(audios, texts, spks):
            raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
            w, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            if w.ndim > 1:
                w = w[:, 0]
            dur = len(w) / float(sr)
            if 1.0 <= dur <= 6.5:
                if sr != SR:
                    n16 = int(round(len(w) * (SR / float(sr))))
                    w = np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(w)), w).astype(np.float32)
                clean_txt = str(txt).strip().lower().capitalize() + "."
                by_speaker.setdefault(str(spk), []).append((w, clean_txt, str(spk)))

    speakers = sorted(by_speaker.keys())
    rng = random.Random(42)
    rng.shuffle(speakers)
    val_spks = set(speakers[:6])
    train_items: List[Tuple[np.ndarray, str, str]] = []
    val_items: List[Tuple[np.ndarray, str, str]] = []
    for spk in speakers:
        if spk in val_spks:
            val_items.extend(by_speaker[spk])
        else:
            train_items.extend(by_speaker[spk])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    train_items = train_items[:max_clips]
    val_items = val_items[:160]
    print(
        f"[LibriSpeech] Loaded {len(train_items)} train clips ({len(speakers)-len(val_spks)} speakers) + "
        f"{len(val_items)} held-out clips ({len(val_spks)} unseen speakers).",
        flush=True,
    )
    return train_items, val_items


class FrozenWhisperSmallEncoder:
    """Runs `openai/whisper-small.en` ENCODER ONLY (`768-d`, MPS-accelerated, decoder deleted!)."""

    def __init__(self, model_id: str = "openai/whisper-small.en") -> None:
        from transformers import WhisperFeatureExtractor, WhisperModel

        print(f"[Encoder] Loading frozen {model_id} encoder ONLY...")
        self.fe = WhisperFeatureExtractor.from_pretrained(model_id)
        full = WhisperModel.from_pretrained(model_id)
        self.encoder = full.encoder.eval()
        del full.decoder
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.encoder = self.encoder.to(self.device)
        print(f"[Encoder] Ready on {self.device} (d_model={self.encoder.config.d_model}).")

    def encode_batch_k(self, wavs_16k: List[np.ndarray], k: int = K_SLOTS) -> List[np.ndarray]:
        """Encode list of 16 kHz waveforms -> list of `[K, 768]` float16 temporal-chunk embeddings."""
        if not wavs_16k:
            return []
        inputs = self.fe(wavs_16k, sampling_rate=SR, return_tensors="pt")
        mel = inputs.input_features.to(self.device)
        with torch.no_grad():
            enc_out = self.encoder(mel).last_hidden_state.cpu().numpy().astype(np.float32)  # [B, 1500, 768]
        out: List[np.ndarray] = []
        for i, w in enumerate(wavs_16k):
            nf = max(4, min(1500, int(math.ceil(len(w) / 320.0))))
            out.append(pool_to_k_bins(enc_out[i, :nf, :], k).astype(np.float16))
        return out


def encode_pairs(
    enc: FrozenWhisperSmallEncoder,
    pairs: List[Tuple[np.ndarray, Optional[np.ndarray]]],
    batch_size: int = 8,
    label: str = "clips",
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode `(mic_wav, asst_wav_or_None)` pairs -> `(mic_feats [N, K, 768], asst_feats [N, K, 768])` float16."""
    N = len(pairs)
    mic_all = np.zeros((N, K_SLOTS, 768), dtype=np.float16)
    asst_all = np.zeros((N, K_SLOTS, 768), dtype=np.float16)

    # Encode all mics in mini-batches
    t0 = time.monotonic()
    for i in range(0, N, batch_size):
        chunk = [p[0] for p in pairs[i : i + batch_size]]
        feats = enc.encode_batch_k(chunk, k=K_SLOTS)
        for j, f in enumerate(feats):
            mic_all[i + j] = f
        if ((i + batch_size) % 240 == 0) or (i + batch_size >= N):
            print(f"  [{label}:mic] {min(N, i + batch_size)}/{N} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Encode only non-None assistant clips (silent asst stays exact zeros!)
    non_empty_idx = [i for i, p in enumerate(pairs) if p[1] is not None]
    t1 = time.monotonic()
    for i in range(0, len(non_empty_idx), batch_size):
        idxs = non_empty_idx[i : i + batch_size]
        chunk = [pairs[idx][1] for idx in idxs]  # type: ignore[misc]
        feats = enc.encode_batch_k(chunk, k=K_SLOTS)
        for idx, f in zip(idxs, feats):
            asst_all[idx] = f
    if non_empty_idx:
        print(f"  [{label}:asst] {len(non_empty_idx)} non-silent speaker clips ({time.monotonic() - t1:.1f}s)", flush=True)
    return mic_all, asst_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Path B real-speech + duplex-echo dataset.")
    parser.add_argument("--out_dir", type=str, default="artifacts/path_b_data")
    parser.add_argument("--max_libri", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # 1. Real multi-speaker human speech (LibriSpeech dev-clean)
    libri_train, libri_val = download_and_list_librispeech(out_dir, max_clips=args.max_libri)

    # 2. Synthesize Kokoro voice-agent, assistant lines, backchannels, fit sentences, and held-out QA
    print("[Kokoro] Synthesizing assistant lines, backchannels, voice-agent turns, and held-out QA...")
    tts = TTSBackend(engine="kokoro", kokoro_voice="af_heart")

    asst_wavs = [_resample_24k_to_16k(tts.synthesize(line, role="assistant")[0]) for line in ASSISTANT_SPOKEN_LINES]
    bc_wavs = [
        _resample_24k_to_16k(tts.synthesize(p, role="user" if i % 2 == 0 else "assistant")[0])
        for i, p in enumerate(BACKCHANNEL_PHRASES)
    ]

    # Voice-agent commands (both voices!)
    va_audio: List[Tuple[np.ndarray, str, str, str]] = []
    for i, (u_txt, idle_tgt, barge_tgt) in enumerate(VOICE_AGENT_TURNS):
        for role in ("user", "assistant"):
            w = _resample_24k_to_16k(tts.synthesize(u_txt, role=role)[0])
            va_audio.append((w, u_txt, idle_tgt, barge_tgt))

    # Held-out 30 QA questions + 10 voice intents (NEVER seen in training!)
    qa_test_wavs = [
        _resample_24k_to_16k(tts.synthesize(item["spoken"], role="user" if i % 2 == 0 else "assistant")[0])
        for i, item in enumerate(HELD_OUT_QA + HELD_OUT_INTENTS)
    ]

    # 200 fit sentences from exp_l5_ridge_audio (extra diverse QA/statement grounding!)
    fit_sents = build_fit_sentences()[:180]
    fit_sent_wavs = [
        _resample_24k_to_16k(tts.synthesize(s, role="user" if i % 2 == 0 else "assistant")[0])
        for i, s in enumerate(fit_sents)
    ]

    # 3. Assemble ALL training & validation examples
    train_pairs: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
    train_meta: List[Dict[str, str]] = []

    val_pairs: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
    val_meta: List[Dict[str, str]] = []

    def _add(split: str, mic_w: np.ndarray, asst_w: Optional[np.ndarray], sys_p: str, tgt: str, task: str, raw_txt: str) -> None:
        if split == "train":
            train_pairs.append((mic_w, asst_w))
            train_meta.append({"sys": sys_p, "target": tgt, "task": task, "text": raw_txt})
        else:
            val_pairs.append((mic_w, asst_w))
            val_meta.append({"sys": sys_p, "target": tgt, "task": task, "text": raw_txt})

    # --- Task 1: Real Human Speech Grounding (Clean + Echo-Mixed!) ---
    for idx, (w, txt, spk) in enumerate(libri_train):
        if idx % 3 == 0:
            # 33% mixed with realistic MacBook speaker echo so L4 learns to read real human speech THROUGH echo!
            a_src = rng.choice(asst_wavs)
            a_aligned, u_aligned = mix_same_length(a_src, w, b_offset_frac=rng.uniform(0.0, 0.3))
            echo = simulate_macbook_echo(a_aligned, rng)
            mic_mix = np.clip(echo + u_aligned * rng.uniform(0.6, 1.1), -1.0, 1.0).astype(np.float32)
            _add("train", mic_mix, a_aligned, ASR_GROUNDING_SYSTEM_PROMPT, txt, "real_speech_echo", txt)
        else:
            _add("train", w, None, ASR_GROUNDING_SYSTEM_PROMPT, txt, "real_speech_clean", txt)

    for idx, (w, txt, spk) in enumerate(libri_val):
        _add("val", w, None, ASR_GROUNDING_SYSTEM_PROMPT, txt, "real_speech_clean", txt)
        if idx < 40:
            a_src = rng.choice(asst_wavs)
            a_aligned, u_aligned = mix_same_length(a_src, w, b_offset_frac=0.15)
            echo = simulate_macbook_echo(a_aligned, rng)
            mic_mix = np.clip(echo + u_aligned * 0.85, -1.0, 1.0).astype(np.float32)
            _add("val", mic_mix, a_aligned, ASR_GROUNDING_SYSTEM_PROMPT, txt, "real_speech_echo", txt)

    # Extra Kokoro grounding sentences (aligns Kokoro & Qwen3 facts too!)
    for s, w in zip(fit_sents, fit_sent_wavs):
        _add("train", w, None, ASR_GROUNDING_SYSTEM_PROMPT, s, "kokoro_grounding", s)

    # --- Task 2: Neural AEC (`<WAIT />` on Silence + Pure MacBook Speaker Echo!) ---
    for i in range(260):
        split = "val" if i >= 220 else "train"
        if i % 4 == 0:
            # Pure room noise / silence
            dur = rng.uniform(1.0, 3.0)
            noise_amp = 10.0 ** (rng.uniform(-58.0, -38.0) / 20.0)
            mic_n = np.random.default_rng(i + 1000).normal(0.0, noise_amp, size=int(dur * SR)).astype(np.float32)
            _add(split, mic_n, None, DUPLEX_AUDIO_SYSTEM_PROMPT, "<WAIT />", "silence_wait", "")
        else:
            # Pure speaker echo (mic = room_echo(asst), NO user talking -> MUST output <WAIT />!)
            a_src = rng.choice(asst_wavs)
            # Random 1.5..4.0s slice of assistant speech
            slice_len = min(len(a_src), int(rng.uniform(1.5, 4.0) * SR))
            start = rng.randint(0, max(0, len(a_src) - slice_len))
            a_seg = a_src[start : start + slice_len]
            mic_echo = simulate_macbook_echo(a_seg, rng)
            _add(split, mic_echo, a_seg, DUPLEX_AUDIO_SYSTEM_PROMPT, "<WAIT />", "neural_aec_wait", "")

    # --- Task 3: Incomplete Mid-Sentence Turn-Taking (`<WAIT />`) ---
    for i in range(140):
        split = "val" if i >= 120 else "train"
        w, txt, _ = libri_train[(i * 7) % len(libri_train)]
        cut = int(len(w) * rng.uniform(0.35, 0.58))
        if cut >= int(0.6 * SR):
            _add(split, w[:cut], None, DUPLEX_AUDIO_SYSTEM_PROMPT, "<WAIT />", "incomplete_wait", txt)

    # --- Task 4: Backchannels (`<CONTINUE />`) while assistant is speaking ---
    for i in range(90):
        split = "val" if i >= 75 else "train"
        a_src = rng.choice(asst_wavs)
        bc_w = rng.choice(bc_wavs)
        a_aligned, u_aligned = mix_same_length(a_src, bc_w, b_offset_frac=rng.uniform(0.2, 0.6))
        echo = simulate_macbook_echo(a_aligned, rng)
        mic_mix = np.clip(echo + u_aligned * rng.uniform(0.65, 1.15), -1.0, 1.0).astype(np.float32)
        _add(split, mic_mix, a_aligned, DUPLEX_AUDIO_SYSTEM_PROMPT, "<CONTINUE />", "backchannel_continue", "")

    # --- Task 5: Voice-Agent Idle & Barge-In (`<STOP /> + reply / <TOOL>`) ---
    for idx, (u_w, u_txt, idle_tgt, barge_tgt) in enumerate(va_audio):
        split = "val" if idx >= len(va_audio) - 6 else "train"
        # Clean idle turn
        _add(split, u_w, None, DUPLEX_AUDIO_SYSTEM_PROMPT, idle_tgt, "voice_agent_idle", u_txt)
        # Barge-in over assistant speaker echo (3 random echo mixes per train turn!)
        n_rep = 1 if split == "val" else 3
        for _ in range(n_rep):
            a_src = rng.choice(asst_wavs)
            a_aligned, u_aligned = mix_same_length(a_src, u_w, b_offset_frac=rng.uniform(0.05, 0.35))
            echo = simulate_macbook_echo(a_aligned, rng)
            # Include harder cases where user is quieter than speaker echo!
            mic_mix = np.clip(echo + u_aligned * rng.uniform(0.55, 1.15), -1.0, 1.0).astype(np.float32)
            _add(split, mic_mix, a_aligned, DUPLEX_AUDIO_SYSTEM_PROMPT, barge_tgt, "voice_agent_bargein", u_txt)

    # --- Held-Out 30 Spoken QA + 10 Voice Intents (NEVER in train!) ---
    qa_pairs = [(w, None) for w in qa_test_wavs]
    qa_meta = [
        {"id": item["id"], "spoken": item["spoken"], "regex": item["regex"], "is_qa": i < len(HELD_OUT_QA)}
        for i, item in enumerate(HELD_OUT_QA + HELD_OUT_INTENTS)
    ]

    print(
        f"[Dataset] Encoding {len(train_pairs)} train + {len(val_pairs)} val + {len(qa_pairs)} held-out QA pairs "
        "through frozen whisper-small.en encoder..."
    )
    enc = FrozenWhisperSmallEncoder("openai/whisper-small.en")
    tr_mic, tr_asst = encode_pairs(enc, train_pairs, batch_size=8, label="train")
    va_mic, va_asst = encode_pairs(enc, val_pairs, batch_size=8, label="val")
    qa_mic, qa_asst = encode_pairs(enc, qa_pairs, batch_size=8, label="heldout_qa")

    np.savez_compressed(
        out_dir / "features.npz",
        tr_mic=tr_mic,
        tr_asst=tr_asst,
        va_mic=va_mic,
        va_asst=va_asst,
        qa_mic=qa_mic,
        qa_asst=qa_asst,
    )
    (out_dir / "metadata.json").write_text(
        json.dumps({"train": train_meta, "val": val_meta, "heldout_qa": qa_meta}, indent=2),
        encoding="utf-8",
    )
    print(f"[Dataset] Saved Path B dataset -> {out_dir} (train={len(train_meta)}, val={len(val_meta)}, qa={len(qa_meta)})")


if __name__ == "__main__":
    main()
