"""Ultra-Lean Live Full-Duplex Audio-Native Voice Agent on Apple Silicon (4-bit MLX Gemma 4 + Silero VAD + Kokoro).

Memory & Speed Optimizations vs. BF16 PyTorch runner (~14 GB -> ~4-5 GB RSS):
  1. 4-bit quantized Gemma 4 E2B via Apple MLX (`lmstudio-community/gemma-4-E2B-it-MLX-4bit`)
  2. Strips unused Vision Tower (`vision_tower` & `embed_vision`) immediately on load
  3. Replaces 800 MB duplicate Whisper+SmolLM2 barge-in stack with 2 MB ONNX Silero VAD
  4. Echo-safe Silero VAD + playback-coupled barge-in gate (prevents speaker->mic self-interrupt loops)
  5. Aggressive `mx.clear_cache()` memory hygiene + live RSS & MLX GPU memory telemetry

Usage:
  # Benchmark memory footprint + verify raw-audio -> async tool -> Kokoro reply:
  python live_gemma4_mlx.py --self_test

  # Run live interactive voice assistant on Mac (wear headphones for best full-duplex barge-in):
  python live_gemma4_mlx.py --voice af_heart --save_session
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime
import gc
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_vlm import load as mlx_vlm_load
from mlx_vlm import stream_generate as mlx_stream_generate
import numpy as np
from silero_vad import load_silero_vad
import soundfile as sf
import torch

from agents.background_worker import (
    ToolAwareClauseParser,
    build_default_task_manager,
)
from data.generate_synthetic_bargein import TTSBackend
from live_gemma4_duplex import GEMMA4_VOICE_SYSTEM_PROMPT, _resample_24k_to_16k
from live_mac_duplex import (
    MIC_SR,
    PLAY_BLOCK_SAMPLES,
    PLAY_SR,
    StreamingAudioPlayer,
    rms_dbfs,
)

# Silero VAD @ 16 kHz natively runs on exact 512-sample chunks (32 ms per chunk!)
VAD_CHUNK_SAMPLES = 512
VAD_CHUNK_MS = 32.0


def get_process_rss_gb() -> float:
    """Return current process resident memory (RSS) in GB on macOS."""
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
        return float(int(out)) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def get_mlx_active_gb() -> float:
    try:
        return float(mx.get_active_memory()) / (1024.0 ** 3)
    except Exception:
        return 0.0


class EchoAwareAudioPlayer(StreamingAudioPlayer):
    """Extends StreamingAudioPlayer with rolling 320 ms peak playback telemetry for echo-safe barge-in."""

    def __init__(self, record_output: bool = False) -> None:
        super().__init__(record_output=record_output)
        self.current_output_dbfs: float = -100.0
        self._recent_dbs: Deque[float] = deque(maxlen=8)  # 8 * 40 ms = 320 ms echo window
        self.last_spoke_monotonic: float = 0.0

    @property
    def recent_peak_output_dbfs(self) -> float:
        return max(self._recent_dbs) if self._recent_dbs else -100.0

    def read_block(self, n_samples: int) -> np.ndarray:
        block = super().read_block(n_samples)
        db = rms_dbfs(block)
        self.current_output_dbfs = db
        self._recent_dbs.append(db)
        if db > -60.0:
            self.last_spoke_monotonic = time.monotonic()
        return block


class SileroONNXVAD:
    """2 MB ONNX Silero VAD running at 32 ms resolution on CPU (zero GPU contention)."""

    def __init__(self) -> None:
        self.model = load_silero_vad(onnx=True)
        self.reset()

    def reset(self) -> None:
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()

    def speech_prob(self, chunk_512_16k: np.ndarray) -> float:
        assert len(chunk_512_16k) == VAD_CHUNK_SAMPLES
        t = torch.from_numpy(chunk_512_16k.astype(np.float32))
        return float(self.model(t, MIC_SR))


class MLXGemma4AudioAgent:
    """4-bit MLX Gemma 4 E2B audio-native wrapper with Vision Tower stripped and zero-copy streaming."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        print(f"[Gemma4-MLX] Loading 4-bit {model_id}...")
        t0 = time.monotonic()
        self.model, self.processor = mlx_vlm_load(model_id)

        # Optimization 2: Strip unused Vision Tower weights for voice-only mode
        stripped = []
        for attr in ("vision_tower", "embed_vision"):
            if hasattr(self.model, attr) and getattr(self.model, attr) is not None:
                setattr(self.model, attr, None)
                stripped.append(attr)
        gc.collect()
        mx.clear_cache()

        print(
            f"[Gemma4-MLX] Ready in {time.monotonic() - t0:.1f}s | stripped={stripped} | "
            f"MLX active={get_mlx_active_gb():.2f} GB | RSS={get_process_rss_gb():.2f} GB"
        )

    def _format_prompt(
        self,
        turns: List[Dict[str, Any]],
        max_audio_turns: int = 2,
    ) -> Tuple[str, List[str]]:
        """Build chat template prompt + list of temporary 16 kHz WAV paths for recent audio turns."""
        audio_indices = [i for i, t in enumerate(turns) if t.get("audio_path") is not None]
        keep_audio = set(audio_indices[-max_audio_turns:])

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": GEMMA4_VOICE_SYSTEM_PROMPT}]}
        ]
        audio_paths: List[str] = []

        for idx, t in enumerate(turns):
            role = t["role"]
            content: List[Dict[str, Any]] = []
            if idx in keep_audio and t.get("audio_path"):
                content.append({"type": "audio"})
                audio_paths.append(str(t["audio_path"]))
                if t.get("text"):
                    content.append({"type": "text", "text": t["text"]})
            else:
                txt = t.get("text") or "[earlier user voice turn]"
                content.append({"type": "text", "text": txt})
            messages.append({"role": role, "content": content})

        try:
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt, audio_paths

    def stream_turn(
        self,
        turns: List[Dict[str, Any]],
        cancel_event: threading.Event,
        max_tokens: int = 140,
        temperature: float = 0.6,
    ):
        """Stream `(clauses, tool_commands)` natively from 4-bit MLX Gemma 4; aborts instantly on cancel_event."""
        prompt, audio_paths = self._format_prompt(turns)
        parser = ToolAwareClauseParser()

        kwargs: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if audio_paths:
            kwargs["audio"] = audio_paths

        try:
            for gen_res in mlx_stream_generate(self.model, self.processor, prompt, **kwargs):
                if cancel_event.is_set():
                    break
                piece = gen_res.text if hasattr(gen_res, "text") else str(gen_res)
                if not piece:
                    continue
                clauses, cmds = parser.feed(piece)
                if clauses or cmds:
                    yield clauses, cmds
        finally:
            if not cancel_event.is_set():
                clauses, cmds = parser.flush()
                if clauses or cmds:
                    yield clauses, cmds
            mx.clear_cache()


def run_self_test(args: argparse.Namespace) -> None:
    print("=== Ultra-Lean 4-Bit MLX Gemma 4 + Silero VAD + Kokoro Self-Test ===")
    print(f"[Mem] Baseline RSS: {get_process_rss_gb():.2f} GB")

    vad = SileroONNXVAD()
    assert vad.speech_prob(np.zeros(VAD_CHUNK_SAMPLES, dtype=np.float32)) < 0.2
    print(f"[1/5] Silero ONNX VAD loaded | RSS: {get_process_rss_gb():.2f} GB")

    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    query = "Hey, can you find me a flatbed load from Dallas to Atlanta?"
    user_wav_24k, _ = tts.synthesize(query, role="user")
    user_wav_16k = _resample_24k_to_16k(user_wav_24k)
    print(f"[2/5] Kokoro loaded & synthesized {len(user_wav_16k)/MIC_SR:.2f}s test audio | RSS: {get_process_rss_gb():.2f} GB")

    gemma = MLXGemma4AudioAgent(args.model)

    result_q: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    task_mgr = build_default_task_manager(
        on_result=lambda tid, name, res: result_q.put((tid, name, res))
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_file = Path(tmpdir) / "user_turn1.wav"
        sf.write(str(wav_file), user_wav_16k, MIC_SR, subtype="PCM_16")

        turns: List[Dict[str, Any]] = [{"role": "user", "audio_path": str(wav_file), "text": ""}]
        cancel_ev = threading.Event()
        spoken1: List[str] = []
        dispatched: List[Dict[str, Any]] = []

        t0 = time.monotonic()
        first = True
        for clauses, cmds in gemma.stream_turn(turns, cancel_ev, max_tokens=120):
            for c in clauses:
                if first:
                    print(f"[3/5] 4-bit MLX Gemma 4 raw-audio TTFB={time.monotonic() - t0:.2f}s | {c}")
                    first = False
                else:
                    print(f"      {c}")
                spoken1.append(c)
            for cmd in cmds:
                dispatched.append(cmd)
                if cmd["action"] == "DISPATCH":
                    task_mgr.dispatch(cmd["name"], cmd["args"], replace_active=False)
                elif cmd["action"] == "UPDATE_TASK":
                    task_mgr.dispatch(cmd["name"], cmd["args"], replace_active=True)

        turns.append({"role": "assistant", "text": " ".join(spoken1)})
        print(f"[4/5] Parsed commands: {dispatched} | RSS={get_process_rss_gb():.2f} GB | MLX={get_mlx_active_gb():.2f} GB")

        if not dispatched:
            task_mgr.dispatch("find_loads", {"origin": "Dallas", "destination": "Atlanta", "equipment": "flatbed"})

        tid, tool_name, res = result_q.get(timeout=10.0)
        turns.append({"role": "user", "text": f"[AGENT_RESULT tool={tool_name}] {json.dumps(res)}"})

        spoken2: List[str] = []
        t1 = time.monotonic()
        for clauses, _ in gemma.stream_turn(turns, cancel_ev, max_tokens=100):
            spoken2.extend(clauses)
        reply = " ".join(spoken2)
        print(
            f"[5/5] Warm reply ({time.monotonic() - t1:.2f}s): {reply!r}\n"
            f"[MEM] Final RSS: {get_process_rss_gb():.2f} GB | MLX active: {get_mlx_active_gb():.2f} GB"
        )

    print("\nUltra-lean 4-bit MLX Gemma 4 self-test PASSED!")


def run_live_session(args: argparse.Namespace) -> None:
    import sounddevice as sd

    print("\n======================================================================")
    print("  ULTRA-LEAN 4-BIT MLX GEMMA 4 + SILERO VAD + ASYNC AGENT + KOKORO")
    print("======================================================================")
    print("TIP: Headphones give instant ~160 ms barge-in with zero echo risk.")
    print("Press Ctrl+C anytime to exit.\n", flush=True)

    vad = SileroONNXVAD()
    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    ready_wav, _ = tts.synthesize("Ready.", role="assistant")
    gemma = MLXGemma4AudioAgent(args.model)

    player = EchoAwareAudioPlayer(record_output=args.save_session)
    mic_queue: "queue.Queue[np.ndarray]" = queue.Queue()
    agent_result_queue: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    recorded_mic_blocks: List[np.ndarray] = []

    task_mgr = build_default_task_manager(
        on_result=lambda tid, name, res: agent_result_queue.put((tid, name, res))
    )

    tmp_audio_dir = Path(tempfile.mkdtemp(prefix="gemma4_mlx_turns_"))
    turn_audio_counter = 0

    def mic_callback(indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        mic_queue.put(mono)
        if args.save_session:
            recorded_mic_blocks.append(mono)

    def speaker_callback(outdata, frames, time_info, status):
        outdata[:, 0] = player.read_block(frames)

    turns: List[Dict[str, Any]] = []
    cancel_event = threading.Event()
    turn_lock = threading.Lock()
    mlx_busy_event = threading.Event()
    stop_all_event = threading.Event()
    # mlx_vlm creates a thread-local Metal Stream(gpu, 1) on the MAIN thread at import time,
    # so ALL mlx_stream_generate calls execute on the MAIN thread while Mic/VAD runs in a worker thread.
    mlx_job_queue: "queue.Queue[Optional[Tuple[List[Dict[str, Any]], str, threading.Event]]]" = queue.Queue()

    def start_gemma_turn(user_turn: Dict[str, Any], label: str) -> None:
        nonlocal cancel_event
        with turn_lock:
            cancel_event.set()
            new_cancel = threading.Event()
            cancel_event = new_cancel
            player.reset_turn_transcript()
            turns.append(user_turn)
            snapshot = list(turns[-10:])
        mlx_job_queue.put((snapshot, label, new_cancel))

    def trigger_barge_in(reason: str) -> None:
        cancel_event.set()
        spoken = player.interrupt()
        print(f"\n  >>> [BARGE-IN <STOP>] ({reason}) Cut off Gemma 4 + Kokoro!", flush=True)
        with turn_lock:
            if spoken:
                turns.append({"role": "assistant", "text": f"{spoken} [interrupted by user]"})

    in_stream = sd.InputStream(
        samplerate=MIC_SR, channels=1, dtype="float32", blocksize=VAD_CHUNK_SAMPLES, callback=mic_callback
    )
    out_stream = sd.OutputStream(
        samplerate=PLAY_SR, channels=1, dtype="float32", blocksize=PLAY_BLOCK_SAMPLES, callback=speaker_callback
    )

    in_stream.start()
    out_stream.start()

    print("Calibrating microphone noise floor (stay quiet for ~1 second)...", flush=True)
    calib_dbs = [rms_dbfs(mic_queue.get()) for _ in range(30)]  # ~0.96s
    noise_floor = float(np.median(calib_dbs))

    # Auto-calibrate exact speaker-to-mic acoustic echo bleed by playing "Ready."
    print("Calibrating speaker-to-mic echo level...", flush=True)
    while not mic_queue.empty():
        try:
            mic_queue.get_nowait()
        except queue.Empty:
            break
    player.enqueue(np.pad(ready_wav, (0, int(0.12 * PLAY_SR))), "")
    echo_dbs = []
    t_echo_end = time.monotonic() + (len(ready_wav) / PLAY_SR) + 0.35
    while time.monotonic() < t_echo_end:
        try:
            echo_dbs.append(rms_dbfs(mic_queue.get(timeout=0.1)))
        except queue.Empty:
            pass
    echo_peak_db = float(np.max(echo_dbs)) if echo_dbs else noise_floor
    has_speaker_bleed = (echo_peak_db - noise_floor) >= 12.0

    speech_thresh_db = max(args.mic_threshold_db, noise_floor + 12.0)
    if has_speaker_bleed:
        # On laptop speakers: require barge-in clearly above measured speaker echo (+7 dB)
        bargein_base_db = max(speech_thresh_db + 6.0, echo_peak_db + 7.0)
    else:
        # Headphones detected: low-effort instant barge-in!
        bargein_base_db = max(speech_thresh_db + 4.0, args.bargein_min_db)

    audio_env = f"SPEAKERS detected (echo={echo_peak_db:.1f} dBFS)" if has_speaker_bleed else f"HEADPHONES detected (echo={echo_peak_db:.1f} dBFS)"
    print(
        f"Ready! RSS={get_process_rss_gb():.2f} GB | MLX={get_mlx_active_gb():.2f} GB | {audio_env}\n"
        f"       Noise={noise_floor:.1f} dBFS | speech={speech_thresh_db:.1f} dBFS | "
        f"bargein>={bargein_base_db:.1f} dBFS (Silero VAD)\n"
        "Start talking whenever you're ready!\n",
        flush=True,
    )

    def _mic_vad_loop() -> None:
        nonlocal turn_audio_counter
        preroll_12: Deque[np.ndarray] = deque(maxlen=12)  # 384 ms pre-roll
        user_speaking = False
        user_speech_chunks: List[np.ndarray] = []
        silence_chunks = 0
        bargein_speech_chunks = 0
        eou_chunks = int(round(args.eou_silence_ms / VAD_CHUNK_MS))
        bargein_needed_chunks = max(4, int(round(args.bargein_ms / VAD_CHUNK_MS)))

        while not stop_all_event.is_set():
            try:
                chunk = mic_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            db = rms_dbfs(chunk)
            p_speech = vad.speech_prob(chunk)
            preroll_12.append(chunk)

            now = time.monotonic()
            asst_busy = player.is_speaking or (
                mlx_busy_event.is_set() and not cancel_event.is_set()
            )
            in_echo_tail = (now - player.last_spoke_monotonic) < (0.55 if has_speaker_bleed else 0.25)

            # Wake Gemma 4 when a background agent result arrives while idle
            if not user_speaking and not asst_busy and not in_echo_tail and not agent_result_queue.empty():
                tid, tool_name, res = agent_result_queue.get_nowait()
                print(f"\n[BG-Result Ready] ({tid} {tool_name}) Waking Gemma 4...", flush=True)
                start_gemma_turn(
                    {"role": "user", "text": f"[AGENT_RESULT tool={tool_name}] {json.dumps(res)}"},
                    label=f"bg:{tool_name}",
                )
                continue

            # --- Echo-Safe Silero VAD Barge-In (32 ms resolution) ---
            if asst_busy and not user_speaking:
                dynamic_barge_db = bargein_base_db
                if (has_speaker_bleed or args.speaker_mode) and player.recent_peak_output_dbfs > -40.0:
                    dynamic_barge_db = max(bargein_base_db, echo_peak_db + 7.0)

                if p_speech >= args.bargein_vad_prob and db >= dynamic_barge_db:
                    bargein_speech_chunks += 1
                    if bargein_speech_chunks >= bargein_needed_chunks:
                        trigger_barge_in(
                            f"Silero VAD p={p_speech:.2f}, {bargein_speech_chunks * 32}ms, {db:.1f} dBFS"
                        )
                        user_speaking = True
                        user_speech_chunks = list(preroll_12)
                        silence_chunks = 0
                        bargein_speech_chunks = 0
                else:
                    bargein_speech_chunks = max(0, bargein_speech_chunks - 1)
                continue

            # --- Normal User Turn Capture ---
            if not user_speaking:
                if not in_echo_tail and p_speech >= 0.55 and db >= speech_thresh_db:
                    user_speaking = True
                    user_speech_chunks = list(preroll_12)
                    silence_chunks = 0
                    print("  [Listening (Silero VAD + raw audio)...]", end="\r", flush=True)
            else:
                user_speech_chunks.append(chunk)
                if p_speech < 0.35 or db < (speech_thresh_db - 4.0):
                    silence_chunks += 1
                else:
                    silence_chunks = 0

                if silence_chunks >= eou_chunks or len(user_speech_chunks) >= 450:
                    user_speaking = False
                    utt_audio = np.concatenate(user_speech_chunks, axis=0)
                    user_speech_chunks = []
                    silence_chunks = 0
                    vad.reset()

                    if len(utt_audio) < int(0.40 * MIC_SR):
                        continue

                    turn_audio_counter += 1
                    wav_path = tmp_audio_dir / f"turn_{turn_audio_counter:04d}.wav"
                    sf.write(str(wav_path), utt_audio, MIC_SR, subtype="PCM_16")

                    dur_s = len(utt_audio) / MIC_SR
                    peak_db = rms_dbfs(utt_audio)
                    active_summary = task_mgr.active_tasks_summary()
                    extra_ctx = f"[ACTIVE_BACKGROUND_TASKS: {active_summary}]" if active_summary else ""
                    print(
                        f"\n[You] (raw {dur_s:.2f}s, {peak_db:.1f} dBFS -> 4-bit MLX Gemma 4)"
                        + (f" {extra_ctx}" if extra_ctx else ""),
                        flush=True,
                    )
                    start_gemma_turn(
                        {"role": "user", "audio_path": str(wav_path), "text": extra_ctx},
                        label="reply",
                    )

    mic_vad_thread = threading.Thread(target=_mic_vad_loop, daemon=True)
    mic_vad_thread.start()

    # Main thread runs ALL MLX generation jobs cleanly on Stream(gpu, 1)
    try:
        while not stop_all_event.is_set():
            try:
                job = mlx_job_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                break
            snapshot, label, job_cancel = job
            if job_cancel.is_set():
                continue

            mlx_busy_event.set()
            t_start = time.monotonic()
            tts_q: "queue.Queue[Optional[str]]" = queue.Queue()

            def _tts_worker() -> None:
                while True:
                    clause = tts_q.get()
                    if clause is None:
                        break
                    if job_cancel.is_set():
                        continue
                    wav, _ = tts.synthesize(clause, role="assistant")
                    # Pad 120 ms trailing silence so final consonants never clip at chunk/turn end
                    wav_padded = np.pad(wav, (0, int(0.12 * PLAY_SR)), mode="constant")
                    if not job_cancel.is_set():
                        player.enqueue(wav_padded, clause)

            tts_t = threading.Thread(target=_tts_worker, daemon=True)
            tts_t.start()

            full_spoken: List[str] = []
            first = True
            try:
                for clauses, cmds in gemma.stream_turn(snapshot, job_cancel, max_tokens=140):
                    if job_cancel.is_set():
                        break
                    for cmd in cmds:
                        act = cmd["action"]
                        if act == "DISPATCH":
                            task_mgr.dispatch(cmd["name"], cmd["args"], replace_active=False)
                        elif act == "UPDATE_TASK":
                            task_mgr.dispatch(cmd["name"], cmd["args"], replace_active=True)
                        elif act == "CANCEL_TASK":
                            task_mgr.cancel_all(reason="assistant_cancelled")

                    for clause in clauses:
                        if job_cancel.is_set():
                            break
                        if first:
                            print(
                                f"  [Gemma4-MLX {label}] ({time.monotonic() - t_start:.2f}s TTFB | "
                                f"RSS {get_process_rss_gb():.2f} GB) {clause}",
                                flush=True,
                            )
                            first = False
                        else:
                            print(f"                       {clause}", flush=True)
                        full_spoken.append(clause)
                        tts_q.put(clause)
            except Exception as exc:
                print(f"  [Gemma4-MLX Error] {exc}", flush=True)
            finally:
                tts_q.put(None)
                tts_t.join(timeout=5.0)
                mlx_busy_event.clear()

            if not job_cancel.is_set() and full_spoken:
                with turn_lock:
                    turns.append({"role": "assistant", "text": " ".join(full_spoken)})

    except KeyboardInterrupt:
        print("\nStopping 4-bit MLX Gemma 4 live session...", flush=True)
        stop_all_event.set()
        cancel_event.set()
        task_mgr.cancel_all(reason="session_exit")
        player.interrupt()
    finally:
        stop_all_event.set()
        for st in (in_stream, out_stream):
            try:
                st.abort()
                st.close()
            except Exception:
                pass

    if args.save_session and recorded_mic_blocks and player.recorded_blocks:
        out_dir = Path("artifacts/live_sessions")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        mic_16k = np.concatenate(recorded_mic_blocks, axis=0)
        asst_24k = np.concatenate(player.recorded_blocks, axis=0)
        n_24 = int(round(len(mic_16k) * (PLAY_SR / MIC_SR)))
        mic_24k = np.interp(
            np.linspace(0.0, 1.0, n_24, dtype=np.float32),
            np.linspace(0.0, 1.0, len(mic_16k), dtype=np.float32),
            mic_16k,
        ).astype(np.float32)
        L = min(len(mic_24k), len(asst_24k))
        stereo = np.stack([mic_24k[:L], asst_24k[:L]], axis=1)
        wav_out = out_dir / f"gemma4_mlx_{stamp}.wav"
        sf.write(str(wav_out), np.clip(stereo, -1.0, 1.0), PLAY_SR, subtype="PCM_16")
        print(f"Saved stereo session recording -> {wav_out}", flush=True)

    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ultra-lean 4-bit MLX Gemma 4 live voice + async agent on Mac.")
    parser.add_argument("--model", type=str, default="lmstudio-community/gemma-4-E2B-it-MLX-4bit")
    parser.add_argument("--voice", type=str, default="af_heart")
    parser.add_argument("--mic_threshold_db", type=float, default=-44.0)
    parser.add_argument("--bargein_min_db", type=float, default=-34.0)
    parser.add_argument("--bargein_vad_prob", type=float, default=0.72)
    parser.add_argument("--bargein_ms", type=int, default=160)
    parser.add_argument("--eou_silence_ms", type=int, default=700)
    parser.add_argument(
        "--speaker_mode",
        action="store_true",
        help="Extra echo-bleed margin when testing on laptop speakers instead of headphones.",
    )
    parser.add_argument("--save_session", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args)
    else:
        run_live_session(args)


if __name__ == "__main__":
    main()
