"""Generate a 10-minute 24 kHz stereo synthetic barge-in dataset.

Channel 0 = User
Channel 1 = Assistant

Produces 25-30 scripted mid-sentence barge-in dialogues (plus clean turn-taking
segments to reach ~10 minutes total) where the assistant stops speaking within
2-4 Mimi frames (160-320 ms) of a user interruption and responds to the new request.

Supports:
  1. `kokoro` (fast local 24 kHz neural TTS)
  2. `edge-tts` (fallback neural TTS with native word-boundary timestamps)
  3. `synthetic` (offline formant-burst fallback for dry-run testing without network)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
SAMPLES_PER_FRAME = int(SAMPLE_RATE / FRAME_RATE)  # 1920 samples = 80 ms

# 30 distinct scripted barge-in scenarios (user_prompt, long_asst_response, user_bargein, asst_recovery)
BARGEIN_SCRIPTS: List[Tuple[str, str, str, str]] = [
    (
        "Can you explain how photosynthesis works in plants?",
        "Photosynthesis is the biological process where plants convert sunlight, water, and carbon dioxide into glucose and oxygen inside tiny organelles called chloroplasts.",
        "Wait, stop! Just give me the short one sentence summary.",
        "Sure! Plants use sunlight to turn water and carbon dioxide into sugar and oxygen.",
    ),
    (
        "Tell me about the history of the Apollo moon landings.",
        "The Apollo program began in the early nineteen sixties after President Kennedy challenged NASA to land humans on the moon before the end of the decade, culminating in Apollo eleven.",
        "Hold on, skip ahead to Apollo thirteen.",
        "Got it. Apollo thirteen suffered an oxygen tank explosion in space, and the crew safely returned by looping around the moon.",
    ),
    (
        "What ingredients do I need to make classic Italian risotto?",
        "For traditional Milanese risotto you will need arborio or carnaroli rice, warm chicken or vegetable stock, finely diced shallots, dry white wine, butter, and parmesan cheese.",
        "Actually, pause there. I am dairy free.",
        "No problem! Skip the butter and parmesan, and stir in olive oil and nutritional yeast at the end for creaminess.",
    ),
    (
        "Walk me through setting up a Python virtual environment.",
        "First open your terminal and navigate to your project directory, then run python dash m venv dot venv to create an isolated environment containing its own interpreter and site packages.",
        "Wait a second, I am using uv instead.",
        "Even easier! Just run uv venv to create the environment and uv pip install to add packages.",
    ),
    (
        "How do neural audio codecs compress speech?",
        "Neural audio codecs pass raw waveforms through a convolutional encoder to produce low rate latent frames, which are then discretized using residual vector quantization across multiple codebooks.",
        "Stop right there. What frame rate does Mimi use?",
        "Mimi runs at twelve point five hertz, which is eighty milliseconds per frame at twenty four kilohertz audio.",
    ),
    (
        "Give me a weekend itinerary for Tokyo.",
        "On Saturday morning start at Senso ji temple in Asakusa, walk through Nakamise shopping street for snacks, then take the subway over to Shibuya Crossing and explore Harajuku.",
        "Hang on, I already saw Shibuya. Suggest somewhere quieter.",
        "Sure thing! Try Yanaka Ginza for old neighborhood charm, or take a peaceful stroll through Rikugien Garden.",
    ),
    (
        "Explain how TCP handshakes establish a connection.",
        "A TCP connection begins with a three way handshake where the client sends a synchronize packet with an initial sequence number, the server replies with synchronize acknowledge, and the client confirms.",
        "Wait, what happens if the third packet is lost?",
        "If the final acknowledge is dropped, the server retransmits its synchronize acknowledge until the client confirms or the timer expires.",
    ),
    (
        "What are the main causes of ocean tides?",
        "Ocean tides are driven primarily by the gravitational pull of the moon creating bulges of water on opposite sides of the Earth, combined with the smaller gravitational influence of the sun.",
        "Sorry to interrupt, what is a spring tide?",
        "A spring tide happens when the sun, moon, and Earth line up during full or new moons, producing extra high and extra low tides.",
    ),
    (
        "How should I train for my first five kilometer run?",
        "Start by running three times a week using a walk run interval schedule, gradually increasing your continuous jogging time each week while keeping your pace conversational and relaxed.",
        "Hold on, my knees hurt when I jog on concrete.",
        "Try switching to softer trails or a track, check your shoe cushioning, and mix in cycling or swimming while your joints adapt.",
    ),
    (
        "Describe the difference between supervised and unsupervised learning.",
        "In supervised learning the model trains on labeled input output pairs to predict targets on unseen data, whereas unsupervised learning discovers hidden clusters or structure directly from unlabeled examples.",
        "Wait, where does reinforcement learning fit?",
        "Reinforcement learning is a third paradigm where an agent learns actions through trial and error using reward signals from an environment.",
    ),
    (
        "Tell me how espresso extraction works.",
        "Espresso extraction forces hot water at around nine bars of pressure through a finely ground, tightly tamped puck of coffee, dissolving oils, acids, and sugars in roughly twenty five to thirty seconds.",
        "Stop! Why did my shot taste super sour?",
        "Sour espresso usually means under extraction. Try grinding finer or letting the shot pull a few seconds longer.",
    ),
    (
        "How do airplanes generate lift?",
        "Airplanes generate lift because their wings are angled and shaped to deflect incoming airflow downward while creating lower pressure above the wing and higher pressure underneath.",
        "Wait a minute, can a plane fly upside down?",
        "Yes! By tilting the nose upward to maintain a positive angle of attack, symmetric or aerobatic wings still push air downward and generate lift.",
    ),
    (
        "What is the best way to organize a Git repository?",
        "Keep a clean main branch that always passes tests, create short lived feature branches with descriptive commit messages, and include a clear readme and gitignore file at the root.",
        "Hold up, should I rebase or merge?",
        "Rebase keeps a linear history on private branches, while merge preserves exact branch context on shared branches.",
    ),
    (
        "Explain how lithium ion batteries store energy.",
        "During charging, lithium ions move from the positive cathode through the electrolyte separator and lodge inside the graphite anode, then flow back to release electrical current during discharge.",
        "Pause there. Why do batteries degrade in the cold?",
        "Cold temperatures slow down ion movement through the electrolyte, increasing internal resistance and temporarily cutting usable capacity.",
    ),
    (
        "Can you recommend a high protein vegetarian breakfast?",
        "A great option is a bowl of thick Greek yogurt topped with hemp seeds, walnuts, berries, and a spoonful of peanut butter, or a savory scramble made with firm tofu and spinach.",
        "Actually, I am allergic to nuts.",
        "Thanks for telling me! Go with pumpkin seeds or chia seeds on the yogurt, or try a chickpea flour omelet with veggies.",
    ),
    (
        "How does public key cryptography work?",
        "Public key cryptography uses a mathematically linked pair of keys where anyone can encrypt a message with your public key, but only your secret private key can decrypt it back into readable text.",
        "Wait, how are digital signatures different?",
        "Digital signatures flip the order: you sign with your private key so anyone with your public key can verify the message is authentic.",
    ),
    (
        "Walk me through the water cycle.",
        "Heat from the sun evaporates water from oceans and lakes into vapor, which rises and cools to condense into clouds before falling back to Earth as rain or snow and flowing back to the sea.",
        "Hold on, what is transpiration?",
        "Transpiration is when plants release water vapor into the air through tiny pores on their leaves.",
    ),
    (
        "What makes a good cast iron skillet seasoning?",
        "Seasoning is a hard polymerized layer created by rubbing a whisper thin coat of high smoke point oil onto clean iron and baking it upside down above its smoke point for an hour.",
        "Wait, can I wash cast iron with dish soap?",
        "Yes, a little mild dish soap is completely fine once seasoned—just dry it thoroughly on the stove and wipe on a drop of oil.",
    ),
    (
        "Explain how transformers use self attention.",
        "Self attention projects every token into query, key, and value vectors, computes dot product similarity scores between queries and keys, applies softmax, and takes a weighted sum of the values.",
        "Stop there. Why do we divide by the square root of head dimension?",
        "Scaling keeps the dot products from growing too large, which would push softmax into tiny gradient regions during training.",
    ),
    (
        "Tell me about the planets in the outer solar system.",
        "Beyond the asteroid belt lie the gas giants Jupiter and Saturn, composed mainly of hydrogen and helium, followed by the ice giants Uranus and Neptune with mantles rich in water and ammonia.",
        "Wait, which planet has the most moons right now?",
        "Saturn currently holds the record with well over a hundred confirmed moons, edging out Jupiter.",
    ),
    (
        "How do noise cancelling headphones work?",
        "Active noise cancellation uses tiny outward facing microphones to listen to ambient sounds like airplane engines and plays back an inverted phase sound wave to cancel the noise before it hits your ear.",
        "Hold on, why do they struggle with human voices?",
        "Voices change pitch and volume unpredictably, whereas low steady hums are easy for the processor to predict and invert in real time.",
    ),
    (
        "Give me tips for growing indoor basil.",
        "Place your basil pot in a south facing window with at least six hours of direct sun, water whenever the top inch of soil feels dry, and pinch off flower buds so the leaves stay sweet.",
        "Wait, my apartment has almost no direct sunlight.",
        "Then pick up a small full spectrum LED grow light and run it about twelve hours a day right above the plant.",
    ),
    (
        "How does a microwave oven heat food?",
        "A magnetron emits electromagnetic waves around two point four five gigahertz that cause polar water molecules inside your food to rotate rapidly, generating thermal energy through molecular friction.",
        "Stop, why shouldn't I put metal foil inside?",
        "Thin metal edges concentrate electric fields and can cause sparks that damage the microwave or start a fire.",
    ),
    (
        "What is the difference between RAM and SSD storage?",
        "RAM is ultra fast volatile memory that holds active programs and data while your computer is powered on, whereas an SSD provides slower non volatile flash storage that keeps your files saved when powered off.",
        "Wait a second, what about GPU VRAM?",
        "VRAM is specialized high bandwidth memory right on the graphics card built for feeding massive parallel tensors to GPU cores.",
    ),
    (
        "Explain how sourdough starter works.",
        "A sourdough starter is a living culture of wild yeast and lactic acid bacteria living in flour and water; the yeast produces carbon dioxide bubbles for rise while the bacteria create tangy flavor.",
        "Hold on, how often do I need to feed it?",
        "Feed it once or twice daily at room temperature, or keep it in the fridge and refresh it just once a week.",
    ),
    (
        "Tell me how GPS calculates my location.",
        "Your phone receives precise timestamped radio signals from at least four orbiting satellites, measures the tiny travel time differences, and uses trilateration to pinpoint your latitude, longitude, and altitude.",
        "Wait, why does it need four satellites instead of three?",
        "The fourth satellite corrects small timing errors in your phone's quartz clock so the distance measurements stay accurate.",
    ),
    (
        "How do vaccines train the immune system?",
        "Vaccines introduce a harmless piece or blueprint of a pathogen so your immune cells learn to recognize its antigens and build memory cells ready to neutralize the real infection rapidly.",
        "Sorry, pause for a second. Why do some vaccines need boosters?",
        "Boosters remind your immune system over time, raising antibody levels and strengthening long term memory against new variants.",
    ),
    (
        "What causes the northern lights?",
        "Solar wind sends charged particles racing toward Earth where our magnetic field funnels them toward the poles, exciting oxygen and nitrogen atoms in the upper atmosphere so they glow green and violet.",
        "Wait, when is the best month to see them?",
        "Late September through March offers the darkest northern skies, especially around the equinoxes.",
    ),
    (
        "Explain what a database index does.",
        "A database index builds a sorted auxiliary data structure such as a B tree over one or more columns so queries can jump straight to matching rows instead of scanning the entire table.",
        "Hold on, is there a downside to indexing every column?",
        "Yes! Every extra index takes disk space and slows down inserts and updates because the database must keep all indexes synchronized.",
    ),
    (
        "How do hummingbirds hover in midair?",
        "Unlike most birds, hummingbirds beat their wings in a figure eight pattern up to eighty times per second, generating lift on both the forward downstroke and the backward upstroke.",
        "Wait, how do they survive cold nights with that metabolism?",
        "They enter a deep sleep like state called torpor, dropping their heart rate and body temperature to conserve energy until sunrise.",
    ),
]


def _snap_to_frame(num_samples: int) -> int:
    """Round a sample count up to an exact 80 ms Mimi frame boundary."""
    frames = max(1, math.ceil(num_samples / SAMPLES_PER_FRAME))
    return frames * SAMPLES_PER_FRAME


def _pad_to_frame(wav: np.ndarray) -> np.ndarray:
    target = _snap_to_frame(len(wav))
    if len(wav) < target:
        wav = np.pad(wav, (0, target - len(wav)), mode="constant")
    return wav.astype(np.float32)


def _estimate_word_timings(text: str, duration_sec: float, offset_sec: float) -> List[Dict[str, Any]]:
    """Proportional character-weighted fallback word timings when TTS lacks exact boundaries."""
    words = [w for w in text.strip().split() if w]
    if not words or duration_sec <= 0:
        return []
    weights = [max(len(w), 1) for w in words]
    total_w = float(sum(weights))
    cursor = offset_sec
    timings = []
    for w, wt in zip(words, weights):
        w_dur = duration_sec * (wt / total_w)
        timings.append(
            {
                "word": w,
                "start": round(cursor, 4),
                "end": round(cursor + w_dur, 4),
            }
        )
        cursor += w_dur
    return timings


class TTSBackend:
    """Unified TTS wrapper supporting kokoro, edge-tts, and offline synthetic fallback."""

    def __init__(self, engine: str = "auto", kokoro_voice: Optional[str] = None) -> None:
        self.engine = self._resolve_engine(engine)
        self.kokoro_voice = kokoro_voice
        self._kokoro_pipe = None
        if self.engine == "kokoro":
            from kokoro import KPipeline  # type: ignore

            self._kokoro_pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        print(f"[TTSBackend] Selected engine: {self.engine}")

    @staticmethod
    def _resolve_engine(requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            import kokoro  # noqa: F401

            return "kokoro"
        except Exception:
            pass
        if shutil.which("say") is not None:
            return "macos_say"
        try:
            import edge_tts  # noqa: F401

            return "edge-tts"
        except Exception:
            pass
        print("[TTSBackend] WARNING: Neither kokoro, macOS say, nor edge-tts available; using offline synthetic fallback.")
        return "synthetic"

    def synthesize(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Return (mono float32 24 kHz waveform, relative word timings)."""
        if self.engine == "kokoro":
            return self._synth_kokoro(text, role)
        if self.engine == "macos_say":
            return self._synth_macos_say(text, role)
        if self.engine == "edge-tts":
            return self._synth_edge_tts(text, role)
        return self._synth_fallback(text, role)

    def _synth_macos_say(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Native offline macOS speech synthesis at 24 kHz (Daniel=User, Samantha=Assistant)."""
        voice = "Daniel" if role == "user" else "Samantha"
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "utt.wav"
            subprocess.run(
                [
                    "say",
                    "-v",
                    voice,
                    "-o",
                    str(wav_path),
                    "--data-format=LEI16@24000",
                    text,
                ],
                check=True,
            )
            wav, sr = sf.read(str(wav_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            assert len(wav) > 0, "macOS say produced empty audio (requires SpeechSynthesis access)"
            if sr != SAMPLE_RATE:
                wav = torchaudio.functional.resample(
                    torch.from_numpy(wav).unsqueeze(0), sr, SAMPLE_RATE
                ).squeeze(0).numpy().astype(np.float32)
        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        dur = len(wav) / SAMPLE_RATE
        return wav, _estimate_word_timings(text, dur, offset_sec=0.0)

    def _synth_kokoro(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        if self.kokoro_voice and role == "assistant":
            voice = self.kokoro_voice
        else:
            voice = "am_michael" if role == "user" else "af_heart"
        chunks = []
        for _, _, audio in self._kokoro_pipe(text, voice=voice, speed=1.05):
            if audio is not None and len(audio) > 0:
                if isinstance(audio, torch.Tensor):
                    arr = audio.detach().cpu().float().numpy()
                else:
                    arr = np.asarray(audio, dtype=np.float32)
                chunks.append(arr)
        if not chunks:
            return self._synth_fallback(text, role)
        wav = np.concatenate(chunks, axis=0)
        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        dur = len(wav) / SAMPLE_RATE
        return wav, _estimate_word_timings(text, dur, offset_sec=0.0)

    def _synth_edge_tts(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        import edge_tts  # type: ignore

        voice = "en-US-GuyNeural" if role == "user" else "en-US-AriaNeural"

        async def _run() -> Tuple[bytes, List[Dict[str, Any]]]:
            comm = edge_tts.Communicate(text, voice=voice, boundary="WordBoundary")
            audio_buf = bytearray()
            words: List[Dict[str, Any]] = []
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    audio_buf.extend(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    start_s = chunk["offset"] / 1e7
                    dur_s = chunk["duration"] / 1e7
                    words.append(
                        {
                            "word": chunk["text"],
                            "start": round(start_s, 4),
                            "end": round(start_s + dur_s, 4),
                        }
                    )
            return bytes(audio_buf), words

        mp3_bytes, word_timings = asyncio.run(_run())
        with tempfile.TemporaryDirectory() as tmpdir:
            mp3_path = Path(tmpdir) / "utt.mp3"
            wav_path = Path(tmpdir) / "utt.wav"
            mp3_path.write_bytes(mp3_bytes)
            try:
                waveform, sr = torchaudio.load(str(mp3_path))
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)
                if sr != SAMPLE_RATE:
                    waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
                wav = waveform.squeeze(0).numpy().astype(np.float32)
            except Exception:
                # Fallback via ffmpeg if torchaudio mp3 backend is unavailable
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-loglevel",
                        "error",
                        "-i",
                        str(mp3_path),
                        "-ar",
                        str(SAMPLE_RATE),
                        "-ac",
                        "1",
                        str(wav_path),
                    ],
                    check=True,
                )
                wav, _ = sf.read(str(wav_path), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)

        peak = float(np.max(np.abs(wav))) + 1e-8
        wav = (wav / max(peak, 1.0)) * 0.85
        if not word_timings:
            word_timings = _estimate_word_timings(text, len(wav) / SAMPLE_RATE, offset_sec=0.0)
        return wav, word_timings

    def _synth_fallback(self, text: str, role: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Deterministic harmonic syllable-burst synthesizer for offline smoke tests."""
        words = [w for w in text.strip().split() if w]
        base_f0 = 135.0 if role == "user" else 225.0
        rng = np.random.default_rng(abs(hash((text, role))) % (2**32))
        segments = []
        timings = []
        cursor_samples = 0

        for w in words:
            w_dur = max(0.16, min(0.55, 0.065 * len(w) + 0.08))
            n = int(w_dur * SAMPLE_RATE)
            t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
            f0 = base_f0 * (1.0 + 0.12 * rng.standard_normal())
            sig = (
                0.5 * np.sin(2.0 * np.pi * f0 * t)
                + 0.3 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
                + 0.15 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
            )
            env = np.hanning(n).astype(np.float32)
            word_wav = (sig * env * 0.35).astype(np.float32)
            gap = np.zeros(int(0.04 * SAMPLE_RATE), dtype=np.float32)

            timings.append(
                {
                    "word": w,
                    "start": round(cursor_samples / SAMPLE_RATE, 4),
                    "end": round((cursor_samples + n) / SAMPLE_RATE, 4),
                }
            )
            segments.extend([word_wav, gap])
            cursor_samples += n + len(gap)

        wav = np.concatenate(segments, axis=0) if segments else np.zeros(SAMPLES_PER_FRAME, dtype=np.float32)
        return wav, timings


def _apply_fade_out(wav: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply a smooth cosine fade-out at the end of a truncated assistant utterance."""
    out = wav.copy()
    fade_n = min(fade_samples, len(out))
    if fade_n > 0:
        curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        out[-fade_n:] *= curve
    return out


def build_bargein_clip(
    tts: TTSBackend,
    script: Tuple[str, str, str, str],
    rng: random.Random,
    stop_min_frames: int = 2,
    stop_max_frames: int = 4,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Construct one stereo 24 kHz clip containing a mid-sentence barge-in.

    Timeline (all transitions snapped to 80 ms Mimi frame boundaries):
      1. Leading silence (3-6 frames)
      2. User speaks prompt on Ch 0
      3. Short turn gap (2-4 frames)
      4. Assistant begins long response on Ch 1
      5. Mid-sentence (~35%-60% through assistant utterance), User interrupts on Ch 0
      6. Assistant continues for `stop_frames` in [2, 4] (160-320 ms), fades to silence
      7. After User finishes interruption (+ 2-3 frames), Assistant speaks recovery response
      8. Trailing silence (4-6 frames)
    """
    user_prompt, asst_long, user_bargein, asst_recovery = script

    u1_wav, _ = tts.synthesize(user_prompt, role="user")
    a1_wav, a1_words = tts.synthesize(asst_long, role="assistant")
    u2_wav, _ = tts.synthesize(user_bargein, role="user")
    a2_wav, a2_words = tts.synthesize(asst_recovery, role="assistant")

    lead_frames = rng.randint(3, 6)
    gap1_frames = rng.randint(2, 4)
    stop_frames = rng.randint(stop_min_frames, stop_max_frames)
    gap2_frames = rng.randint(2, 3)
    tail_frames = rng.randint(4, 6)

    u1_start = lead_frames * SAMPLES_PER_FRAME
    u1_end = u1_start + len(u1_wav)

    a1_start = _snap_to_frame(u1_end) + gap1_frames * SAMPLES_PER_FRAME

    # Choose barge-in onset mid-sentence on exact 80 ms frame boundary
    frac = rng.uniform(0.35, 0.58)
    barge_offset_frames = max(6, int((len(a1_wav) * frac) // SAMPLES_PER_FRAME))
    barge_in_sample = a1_start + barge_offset_frames * SAMPLES_PER_FRAME

    # Assistant stops 2-4 frames (160-320 ms) after user barge-in starts
    a1_cut_sample = barge_in_sample + stop_frames * SAMPLES_PER_FRAME
    a1_keep_len = min(len(a1_wav), max(SAMPLES_PER_FRAME, a1_cut_sample - a1_start))
    fade_samples = min(int(0.03 * SAMPLE_RATE), a1_keep_len)  # 30 ms smooth fade
    a1_trunc = _apply_fade_out(a1_wav[:a1_keep_len], fade_samples=fade_samples)
    a1_end = a1_start + len(a1_trunc)

    # User interruption on Ch 0 starting exactly at barge_in_sample
    u2_start = barge_in_sample
    u2_end = u2_start + len(u2_wav)

    # Assistant recovery begins right after user finishes interrupting (+ 2-3 frames)
    a2_start = max(_snap_to_frame(u2_end), _snap_to_frame(a1_end)) + gap2_frames * SAMPLES_PER_FRAME
    a2_end = a2_start + len(a2_wav)

    total_samples = _snap_to_frame(max(u2_end, a2_end)) + tail_frames * SAMPLES_PER_FRAME
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    # Channel 0: User
    stereo[u1_start:u1_end, 0] += u1_wav
    stereo[u2_start:u2_end, 0] += u2_wav

    # Channel 1: Assistant
    stereo[a1_start:a1_end, 1] += a1_trunc
    stereo[a2_start:a2_end, 1] += a2_wav

    stereo = np.clip(stereo, -1.0, 1.0)

    # Collect absolute assistant word timings (keep only words spoken before truncation)
    a1_start_sec = a1_start / SAMPLE_RATE
    a1_end_sec = a1_end / SAMPLE_RATE
    a2_start_sec = a2_start / SAMPLE_RATE

    asst_word_timings: List[Dict[str, Any]] = []
    for w in a1_words:
        w_start = a1_start_sec + float(w["start"])
        w_end = min(a1_end_sec, a1_start_sec + float(w["end"]))
        if w_start < a1_end_sec - 0.04:
            asst_word_timings.append(
                {"word": w["word"], "start": round(w_start, 4), "end": round(w_end, 4)}
            )
    for w in a2_words:
        asst_word_timings.append(
            {
                "word": w["word"],
                "start": round(a2_start_sec + float(w["start"]), 4),
                "end": round(a2_start_sec + float(w["end"]), 4),
            }
        )

    meta = {
        "duration_sec": round(total_samples / SAMPLE_RATE, 4),
        "num_frames": total_samples // SAMPLES_PER_FRAME,
        "barge_in_times_sec": [round(barge_in_sample / SAMPLE_RATE, 4)],
        "barge_in_frames": [barge_in_sample // SAMPLES_PER_FRAME],
        "assistant_stop_frames": stop_frames,
        "assistant_stop_latency_ms": int(stop_frames * 80),
        "user_prompt": user_prompt,
        "asst_initial": asst_long,
        "user_bargein": user_bargein,
        "asst_recovery": asst_recovery,
        "assistant_words": asst_word_timings,
    }
    return stereo, meta


def generate_dataset(
    config_path: str,
    output_dir: Optional[str] = None,
    tts_engine: str = "auto",
    num_clips_override: Optional[int] = None,
    target_duration_override: Optional[float] = None,
) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    data_cfg = cfg["data"]

    out_root = Path(output_dir or data_cfg["raw_audio_dir"])
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    num_clips = int(num_clips_override or data_cfg.get("num_bargein_clips", 28))
    target_duration = float(target_duration_override or data_cfg.get("synthetic_duration_sec", 600))
    stop_min = int(data_cfg.get("bargein_stop_min_frames", 2))
    stop_max = int(data_cfg.get("bargein_stop_max_frames", 4))

    tts = TTSBackend(engine=tts_engine)

    # Reserve last 2 clips as held-out evaluation clips for eval_bargein.py
    num_val = 2 if num_clips >= 4 else 1
    num_train = num_clips - num_val

    clips_meta: List[Dict[str, Any]] = []
    total_dur = 0.0

    for idx in range(num_clips):
        script = BARGEIN_SCRIPTS[idx % len(BARGEIN_SCRIPTS)]
        stereo, meta = build_bargein_clip(
            tts=tts,
            script=script,
            rng=rng,
            stop_min_frames=stop_min,
            stop_max_frames=stop_max,
        )
        split = "train" if idx < num_train else "val"
        split_dir = train_dir if split == "train" else val_dir
        wav_path = split_dir / f"bargein_{idx:03d}.wav"
        sf.write(str(wav_path), stereo, SAMPLE_RATE, subtype="PCM_16")

        meta["clip_id"] = f"bargein_{idx:03d}"
        meta["split"] = split
        meta["wav_path"] = str(wav_path.resolve())
        clips_meta.append(meta)
        total_dur += meta["duration_sec"]
        print(
            f"[{idx + 1:02d}/{num_clips}] {split:<5s} {wav_path.name} "
            f"dur={meta['duration_sec']:.2f}s barge_in={meta['barge_in_times_sec'][0]:.2f}s "
            f"stop={meta['assistant_stop_latency_ms']}ms"
        )

    # If total duration is below target_duration (default 600s = 10 min), synthesize
    # additional varied-timing barge-in clips in train so the overfit corpus hits ~10 minutes.
    extra_idx = num_clips
    while total_dur < target_duration and num_clips_override is None:
        script = BARGEIN_SCRIPTS[extra_idx % len(BARGEIN_SCRIPTS)]
        stereo, meta = build_bargein_clip(
            tts=tts,
            script=script,
            rng=rng,
            stop_min_frames=stop_min,
            stop_max_frames=stop_max,
        )
        wav_path = train_dir / f"bargein_{extra_idx:03d}.wav"
        sf.write(str(wav_path), stereo, SAMPLE_RATE, subtype="PCM_16")
        meta["clip_id"] = f"bargein_{extra_idx:03d}"
        meta["split"] = "train"
        meta["wav_path"] = str(wav_path.resolve())
        clips_meta.append(meta)
        total_dur += meta["duration_sec"]
        extra_idx += 1

    manifest = {
        "sample_rate": SAMPLE_RATE,
        "frame_rate": FRAME_RATE,
        "tts_engine": tts.engine,
        "total_clips": len(clips_meta),
        "total_duration_sec": round(total_dur, 2),
        "clips": clips_meta,
    }
    manifest_path = out_root / "metadata.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\nDone! Generated {len(clips_meta)} stereo 24 kHz clips "
        f"({total_dur / 60.0:.2f} minutes total) -> {manifest_path}"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic 24 kHz stereo barge-in dataset.")
    parser.add_argument("--config", type=str, default="configs/poc_150m.yaml")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--tts",
        type=str,
        default="auto",
        choices=["auto", "kokoro", "macos_say", "edge-tts", "synthetic"],
        help="TTS backend to use.",
    )
    parser.add_argument(
        "--num_clips",
        type=int,
        default=None,
        help="Optional fixed number of clips (skips padding to 600s when set).",
    )
    parser.add_argument(
        "--target_duration_sec",
        type=float,
        default=None,
        help="Target total dataset duration in seconds (default from config: 600s).",
    )
    args = parser.parse_args()
    generate_dataset(
        config_path=args.config,
        output_dir=args.output_dir,
        tts_engine=args.tts,
        num_clips_override=args.num_clips,
        target_duration_override=args.target_duration_sec,
    )


if __name__ == "__main__":
    main()
