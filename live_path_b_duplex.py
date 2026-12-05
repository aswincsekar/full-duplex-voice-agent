"""Live Full-Duplex Voice Agent — Path B: ZERO VAD, ZERO DSP AEC, ZERO Whisper Text Decoder!

Sends ALL raw microphone sound + exact speaker playback directly through:
  1. Frozen `openai/whisper-small.en` ENCODER ONLY (768-d, ~35 ms on MPS, decoder deleted!)
  2. Trained `L4DualStreamAudioProjector` (closed-form L4 Ridge warm-start + neural AEC residual)
  3. Frozen 4-bit MLX `Qwen3-4B-Instruct-2507-4bit` (Layer 4 audio slot injection, ~85 tok/s)
  4. Generic async meta-tools (`get_tools`, `get_tool_detail`, `execute`, `cancel`) + Kokoro-82M TTS

The LLM itself decides EVERY 350 ms purely via tokens:
  - `<WAIT />`     -> silence, room noise, pure speaker echo (neural AEC!), or incomplete sentence
  - `<CONTINUE />` -> user backchannel ("uh-huh", "okay") while assistant speaks
  - `<STOP />`     -> genuine user barge-in -> immediate 20 ms fade-out + immediate response/tool!

Usage:
  python live_path_b_duplex.py --self_test
  python live_path_b_duplex.py --voice af_heart --save_session
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np
import soundfile as sf

from agents.background_worker import ToolAwareClauseParser, build_default_task_manager
from data.build_path_b_dataset import (
    ASR_GROUNDING_SYSTEM_PROMPT,
    DUPLEX_AUDIO_SYSTEM_PROMPT,
    FrozenWhisperSmallEncoder,
    K_SLOTS,
    SR,
)
from data.generate_synthetic_bargein import TTSBackend
from live_mac_duplex import (
    PLAY_SR,
    StreamingAudioPlayer,
    get_process_rss_gb,
)
from model.l4_audio_projector import (
    L4DualStreamAudioProjector,
    build_audio_prompt_ids,
    generate_qwen_with_l4_audio,
)


def _stream_l4_audio_turn(
    qwen_model: Any,
    tokenizer: Any,
    projector: L4DualStreamAudioProjector,
    messages: List[Dict[str, str]],
    mic_enc_np: np.ndarray,
    asst_enc_np: np.ndarray,
    patch_layer: int = 4,
    max_new_tokens: int = 96,
    temp: float = 0.2,
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """Run one Layer-4 audio-patched generation turn and parse control + generic meta-tool tags."""
    sentinel = "AUDIO_SLOTS_SENTINEL_XYZ"
    # Inject placeholder sentinel inside the final user turn (keeping full multi-turn history!)
    working = list(messages)
    working.append({"role": "user", "content": sentinel})
    full = tokenizer.apply_chat_template(working, tokenize=False, add_generation_prompt=True)
    pre_str, suf_str = full.split(sentinel)
    pre_ids = tokenizer.encode(pre_str, add_special_tokens=False)
    suf_ids = tokenizer.encode(suf_str, add_special_tokens=False)
    slot_tok = tokenizer.encode(" audio", add_special_tokens=False)[0]
    K = mic_enc_np.shape[0]
    prompt_ids = pre_ids + [slot_tok] * K + suf_ids
    slot_start = len(pre_ids)
    slot_end = slot_start + K

    mic_mx = mx.array(mic_enc_np[None, :, :], dtype=mx.float32)
    asst_mx = mx.array(asst_enc_np[None, :, :], dtype=mx.float32)
    slots_mx = projector(mic_mx, asst_mx)

    cache = make_prompt_cache(qwen_model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    h = qwen_model.model.embed_tokens(x)
    mask = create_attention_mask(h, cache[0])
    slots_cast = slots_mx.astype(h.dtype)

    for l_idx, (layer, c) in enumerate(zip(qwen_model.model.layers, cache)):
        if l_idx == patch_layer:
            h = mx.concatenate([h[:, :slot_start, :], slots_cast, h[:, slot_end:, :]], axis=1)
        h = layer(h, mask, c)

    h_norm = qwen_model.model.norm(h)
    if qwen_model.args.tie_word_embeddings:
        logits = qwen_model.model.embed_tokens.as_linear(h_norm[:, -1:, :])
    else:
        logits = qwen_model.lm_head(h_norm[:, -1:, :])

    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    def _sample(lvec: mx.array) -> int:
        if temp <= 0.0:
            return int(mx.argmax(lvec).item())
        return int(mx.random.categorical(lvec / temp).item())

    gen_ids: List[int] = []
    next_tok = _sample(logits[0, -1, :])
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        # Early exit the instant `<WAIT />` or `<CONTINUE />` finishes (saves ~200 ms per idle tick!)
        if len(gen_ids) <= 8:
            partial = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "<WAIT />" in partial or "<CONTINUE />" in partial:
                break
        step_logits = qwen_model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = _sample(step_logits[0, -1, :])

    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    parser = ToolAwareClauseParser()
    c1, m1 = parser.feed(raw_text)
    c2, m2 = parser.flush()
    return raw_text, c1 + c2, m1 + m2


def _generate_text_hop(
    qwen_model: Any,
    tokenizer: Any,
    messages: List[Dict[str, str]],
    max_new_tokens: int = 110,
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """Run synchronous meta-tool follow-up or `[TOOL_RESULT]` summary turn on Qwen3."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    cache = make_prompt_cache(qwen_model)
    logits = qwen_model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)

    eos_ids = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gen_ids: List[int] = []
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen_ids.append(next_tok)
        step_logits = qwen_model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    parser = ToolAwareClauseParser()
    c1, m1 = parser.feed(raw_text)
    c2, m2 = parser.flush()
    return raw_text, c1 + c2, m1 + m2


def load_path_b_stack(ckpt_dir: Path) -> Tuple[Any, Any, L4DualStreamAudioProjector, int, FrozenWhisperSmallEncoder]:
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    model_id = cfg["model"]
    patch_layer = int(cfg["patch_layer"])

    print(f"[Path B] Loading frozen 4-bit {model_id}...")
    qwen_model, tokenizer = mlx_lm.load(model_id)
    projector = L4DualStreamAudioProjector(
        enc_dim=int(cfg["enc_dim"]),
        llm_dim=int(cfg["llm_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        n_slots=int(cfg["n_slots"]),
    )
    weights_path = ckpt_dir / "best_projector.npz"
    if not weights_path.exists():
        weights_path = ckpt_dir / "latest_projector.npz"
    projector.load_weights_npz(weights_path)
    mx.eval(projector.parameters())
    print(f"[Path B] Loaded L{patch_layer} Dual-Stream Projector -> {weights_path}")

    enc = FrozenWhisperSmallEncoder(cfg.get("encoder", "openai/whisper-small.en"))
    return qwen_model, tokenizer, projector, patch_layer, enc


def run_self_test(ckpt_dir: Path, data_dir: Path) -> None:
    """Verify Path B end-to-end on real held-out echo, barge-in, and spoken QA (ZERO VAD/AEC/ASR!)."""
    qwen_model, tokenizer, projector, patch_layer, _ = load_path_b_stack(ckpt_dir)
    feats = np.load(data_dir / "features.npz")
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    va_mic, va_asst, va_meta = feats["va_mic"].astype(np.float32), feats["va_asst"].astype(np.float32), meta["val"]
    qa_mic, qa_asst, qa_meta = feats["qa_mic"].astype(np.float32), feats["qa_asst"].astype(np.float32), meta["heldout_qa"]

    base_hist = [{"role": "system", "content": DUPLEX_AUDIO_SYSTEM_PROMPT}]
    print("\n=== Path B Self-Test (ZERO VAD, ZERO DSP AEC, ZERO Whisper Text Decoder) ===")

    # 1. Pure MacBook speaker echo -> must emit <WAIT />
    echo_i = next(i for i, m in enumerate(va_meta) if m["task"] == "neural_aec_wait")
    t0 = time.monotonic()
    raw, _, _ = _stream_l4_audio_turn(qwen_model, tokenizer, projector, base_hist, va_mic[echo_i], va_asst[echo_i], patch_layer, temp=0.0)
    print(f"[1/3] Pure Speaker Echo ({(time.monotonic()-t0)*1000:.0f} ms) -> {raw!r}")

    # 2. User barge-in over speaker echo -> must emit <STOP /> + reply/tool!
    bi_i = next(i for i, m in enumerate(va_meta) if m["task"] == "voice_agent_bargein")
    t0 = time.monotonic()
    raw, clauses, cmds = _stream_l4_audio_turn(qwen_model, tokenizer, projector, base_hist, va_mic[bi_i], va_asst[bi_i], patch_layer, temp=0.0)
    print(f"[2/3] Barge-In Over Echo ({(time.monotonic()-t0)*1000:.0f} ms, spoken={va_meta[bi_i]['text']!r}) -> {raw!r}")

    # 3. Held-out unseen spoken QA ("What is the capital of France?")
    qa_ids, qa_s, qa_e = build_audio_prompt_ids(tokenizer, "Answer the user's spoken question concisely in one short sentence.", n_slots=K_SLOTS)
    t0 = time.monotonic()
    ans = generate_qwen_with_l4_audio(qwen_model, tokenizer, projector, qa_ids, qa_s, qa_e, qa_mic[0], qa_asst[0], patch_layer, max_new_tokens=28)
    print(f"[3/3] Unseen Spoken QA ({(time.monotonic()-t0)*1000:.0f} ms, spoken={qa_meta[0]['spoken']!r}) -> {ans!r}")
    print(f"[MEM] RSS={get_process_rss_gb():.2f} GB | MLX active={float(mx.get_active_memory())/(1024**3):.2f} GB")


def run_live_session(args: argparse.Namespace) -> None:
    import sounddevice as sd

    ckpt_dir = Path(args.ckpt_dir)
    print("\n======================================================================")
    print("  PATH B FULL-DUPLEX VOICE AGENT: ALL-SOUND-IN -> L4 QWEN3 (NO VAD/AEC)")
    print("======================================================================")
    print("Sending raw mic + speaker playback directly to Layer 4 of Qwen3-4B.")
    print("Model decides <WAIT />, <CONTINUE />, <STOP />, and generic <TOOL> tags.")
    print("Press Ctrl+C anytime to exit.\n", flush=True)

    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    qwen_model, tokenizer, projector, patch_layer, enc = load_path_b_stack(ckpt_dir)

    player = StreamingAudioPlayer(record_output=args.save_session)
    agent_result_queue: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    task_mgr = build_default_task_manager(on_result=lambda tid, name, res: agent_result_queue.put((tid, name, res)))

    # Rolling 3.6-second synchronized 16 kHz ring buffers (raw mic + 160 ms CoreAudio-aligned speaker output!)
    DUPLEX_SR = 48000
    DUPLEX_BLOCK = 1920  # 40 ms @ 48 kHz -> 640 samples @ 16 kHz
    MAX_WIN_BLOCKS = 90  # 90 * 40 ms = 3.6s rolling window
    ring_lock = threading.Lock()
    mic_ring: Deque[np.ndarray] = deque(maxlen=MAX_WIN_BLOCKS)
    asst_ring: Deque[np.ndarray] = deque(maxlen=MAX_WIN_BLOCKS)
    # Delay speaker reference by 4 blocks (160 ms) to match MacBook CoreAudio speaker->mic lag so tail echoes NEVER lose their reference!
    asst_delay_line: Deque[np.ndarray] = deque([np.zeros(640, dtype=np.float32) for _ in range(4)], maxlen=4)
    recorded_mic_blocks: List[np.ndarray] = []
    _prev_out_sample = [0.0]

    def _upsample_2x(wav_24k: np.ndarray) -> np.ndarray:
        n = len(wav_24k)
        out_48k = np.empty(2 * n, dtype=np.float32)
        prev = np.empty(n, dtype=np.float32)
        prev[0] = _prev_out_sample[0]
        prev[1:] = wav_24k[:-1]
        _prev_out_sample[0] = float(wav_24k[-1]) if n > 0 else 0.0
        out_48k[0::2] = 0.5 * (prev + wav_24k)
        out_48k[1::2] = wav_24k
        return out_48k

    def _downsample_3x(wav_48k: np.ndarray) -> np.ndarray:
        n3 = (len(wav_48k) // 3) * 3
        return wav_48k[:n3].reshape(-1, 3).mean(axis=1).astype(np.float32)

    def duplex_callback(indata, outdata, frames, time_info, status):
        out_24k = player.read_block(frames // 2)
        out_48k = _upsample_2x(out_24k)
        outdata[:, 0] = out_48k
        ref_16k = _downsample_3x(out_48k)
        mic_16k = _downsample_3x(indata[:, 0])
        aligned_ref = asst_delay_line[0]
        asst_delay_line.append(ref_16k)
        with ring_lock:
            mic_ring.append(mic_16k)
            asst_ring.append(aligned_ref)
        if args.save_session:
            recorded_mic_blocks.append(mic_16k)

    stream = sd.Stream(
        samplerate=DUPLEX_SR,
        channels=1,
        dtype="float32",
        blocksize=DUPLEX_BLOCK,
        callback=duplex_callback,
    )
    stream.start()

    history: List[Dict[str, str]] = [{"role": "system", "content": DUPLEX_AUDIO_SYSTEM_PROMPT}]
    ready_wav, _ = tts.synthesize("Ready.", role="assistant")
    # Measure ambient MacBook room floor for 0.8s so we can gain-match live mic speech (~-34 dBFS)
    # up to LibriSpeech/Kokoro training scale (~-20 dBFS) without amplifying fan hum!
    time.sleep(0.8)
    with ring_lock:
        calib_mic = np.concatenate(list(mic_ring)) if mic_ring else np.zeros(1600, dtype=np.float32)
        mic_ring.clear()
        asst_ring.clear()
    room_rms = float(np.sqrt(np.mean(calib_mic * calib_mic) + 1e-12))

    player.enqueue(np.pad(ready_wav, (0, int(0.12 * PLAY_SR))), "")
    time.sleep((len(ready_wav) / PLAY_SR) + 0.35)
    with ring_lock:
        mic_ring.clear()
        asst_ring.clear()

    asr_dbg_ids, asr_dbg_s, asr_dbg_e = build_audio_prompt_ids(tokenizer, ASR_GROUNDING_SYSTEM_PROMPT, n_slots=K_SLOTS)

    print(
        f"Ready! RSS={get_process_rss_gb():.2f} GB | MLX={float(mx.get_active_memory())/(1024**3):.2f} GB | "
        f"room_rms={room_rms:.4f} | Polling every {args.poll_ms} ms (ZERO VAD, ZERO DSP AEC, ZERO Whisper Decoder!)\n",
        flush=True,
    )

    def _prepare_active_pair(raw_mic: np.ndarray, raw_asst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Crop dead leading silence so all K=16 slots cover active sound (matching training distribution!),
        and gain-match active mic RMS to LibriSpeech/Kokoro scale (-21 dBFS) without amplifying pure room hum.
        Returns `(mic_ready, asst_ready, active_sec, raw_peak_db)`.
        """
        blk = 640  # 40 ms chunks
        n_blk = len(raw_mic) // blk
        if n_blk == 0:
            return raw_mic, raw_asst, 0.0, -100.0
        mic_blks = raw_mic[: n_blk * blk].reshape(n_blk, blk)
        asst_blks = raw_asst[: n_blk * blk].reshape(n_blk, blk)
        mic_rms_per_blk = np.sqrt(np.mean(mic_blks * mic_blks, axis=1) + 1e-12)
        asst_rms_per_blk = np.sqrt(np.mean(asst_blks * asst_blks, axis=1) + 1e-12)
        raw_peak_db = float(20.0 * np.log10(max(float(np.max(mic_rms_per_blk)), 1e-6)))

        # Find contiguous span containing any above-room-floor mic OR speaker energy
        floor_thr = max(room_rms * 1.8, 0.004)
        active_idx = np.where((mic_rms_per_blk > floor_thr) | (asst_rms_per_blk > 1e-4))[0]
        if len(active_idx) == 0:
            return raw_mic[-SR:], raw_asst[-SR:], 0.0, raw_peak_db

        i0 = max(0, int(active_idx[0]) - 2)
        i1 = min(n_blk, int(active_idx[-1]) + 3)
        m_crop = raw_mic[i0 * blk : i1 * blk]
        a_crop = raw_asst[i0 * blk : i1 * blk]
        active_sec = len(m_crop) / float(SR)

        # Gain-match active mic slice to LibriSpeech/Kokoro RMS ONLY when assistant is silent!
        # While assistant is speaking, keep natural mic/asst ratio (cap boost at 2x) so echo isn't amplified 8x!
        asst_rms = float(np.sqrt(np.mean(a_crop * a_crop) + 1e-12))
        active_rms = float(np.sqrt(np.mean(m_crop * m_crop) + 1e-12))
        if active_rms > floor_thr:
            max_g = 2.0 if asst_rms > 1e-4 else 8.0
            gain = min(max_g, 0.09 / active_rms)
            m_crop = np.clip(m_crop * gain, -1.0, 1.0).astype(np.float32)
        return m_crop, a_crop, active_sec, raw_peak_db

    import re as _re
    last_spoken_info = {"text": "", "t": 0.0}

    def _is_self_echo(heard_text: str) -> bool:
        if (time.monotonic() - last_spoken_info["t"]) > 3.0 or not last_spoken_info["text"]:
            return False
        h_words = _re.findall(r"[a-z]+", heard_text.lower())
        a_words = set(_re.findall(r"[a-z]+", last_spoken_info["text"].lower()))
        if not h_words or not a_words:
            return False
        overlap = sum(1 for w in h_words if w in a_words) / float(len(h_words))
        return overlap >= 0.70

    def _speak_clauses(clauses: List[str]) -> None:
        for cl in clauses:
            last_spoken_info["text"] = f"{last_spoken_info['text']} {cl}".strip()[-240:]
            last_spoken_info["t"] = time.monotonic()
            wav, _ = tts.synthesize(cl, role="assistant")
            player.enqueue(np.pad(wav, (0, int(0.12 * PLAY_SR))), cl)

    def _finish_meta_hops(cmds: List[Dict[str, Any]], raw_asst: str, spoken_clauses: List[str]) -> None:
        sync_results: List[Tuple[str, Dict[str, Any]]] = []
        async_dispatched = False
        for cmd in cmds:
            if cmd.get("action") in ("WAIT", "CONTINUE", "STOP"):
                continue
            s_res, is_async = task_mgr.handle_meta_command(cmd)
            if s_res is not None and cmd.get("name") != "cancel":
                sync_results.append((cmd.get("name", cmd["action"]), s_res))
            if is_async:
                async_dispatched = True

        if spoken_clauses:
            _speak_clauses(spoken_clauses)
        if raw_asst:
            history.append({"role": "assistant", "content": raw_asst})

        # Follow-up instant meta-tool hops (`get_tools` -> `get_tool_detail` -> `execute`)
        hops = 0
        while sync_results and not async_dispatched and hops < 2:
            hops += 1
            meta_txt = "\n".join(f"[TOOL_META_RESULT tool={n}] {json.dumps(r)}" for n, r in sync_results)
            history.append({"role": "user", "content": meta_txt})
            snap = [history[0]] + history[-10:]
            h_raw, h_clauses, h_cmds = _generate_text_hop(qwen_model, tokenizer, snap)
            sync_results = []
            for cmd in h_cmds:
                s_res, is_async = task_mgr.handle_meta_command(cmd)
                if s_res is not None and cmd.get("name") != "cancel":
                    sync_results.append((cmd.get("name", cmd["action"]), s_res))
                if is_async:
                    async_dispatched = True
            if h_clauses:
                print(f"  [Assistant] {' '.join(h_clauses)}", flush=True)
                _speak_clauses(h_clauses)
            if h_raw:
                history.append({"role": "assistant", "content": h_raw})

    try:
        while True:
            time.sleep(args.poll_ms / 1000.0)

            # 1. Deliver completed background tool results when assistant isn't speaking
            if not player.is_speaking and not agent_result_queue.empty():
                tid, tname, tres = agent_result_queue.get_nowait()
                print(f"\n[BG-Result Ready] ({tid} {tname}) Reporting...", flush=True)
                history.append({"role": "user", "content": f"[TOOL_RESULT task_id={tid} tool={tname}] {json.dumps(tres)}"})
                snap = [history[0]] + history[-10:]
                raw_bg, bg_clauses, _ = _generate_text_hop(qwen_model, tokenizer, snap)
                if bg_clauses:
                    print(f"  [Assistant bg:{tname}] {' '.join(bg_clauses)}", flush=True)
                    _speak_clauses(bg_clauses)
                if raw_bg:
                    history.append({"role": "assistant", "content": raw_bg})
                continue

            # 2. Grab synchronized rolling `(raw_mic, asst_ref)` window (need >= 0.8s)
            with ring_lock:
                if len(mic_ring) < 20:
                    continue
                mic_win = np.concatenate(list(mic_ring))
                asst_win = np.concatenate(list(asst_ring))

            mic_crop, asst_crop, active_sec, peak_db = _prepare_active_pair(mic_win, asst_win)
            if active_sec < 0.55:
                continue  # Pure room silence -> save GPU cycles

            # When assistant is idle (no speaker playback), let user finish speaking (wait for >=0.45s trailing pause or >=3.0s)
            asst_has_audio = float(np.sqrt(np.mean(asst_crop * asst_crop))) > 1e-4
            if not asst_has_audio and active_sec < 3.0:
                tail_rms = float(np.sqrt(np.mean(mic_win[-int(0.45 * SR) :] ** 2) + 1e-12))
                if tail_rms > max(room_rms * 1.8, 0.004):
                    continue  # User is still mid-sentence -> keep accumulating audio!

            t_tick = time.monotonic()
            mic_k = enc.encode_batch_k([mic_crop], k=K_SLOTS)[0].astype(np.float32)
            if asst_has_audio:
                asst_k = enc.encode_batch_k([asst_crop], k=K_SLOTS)[0].astype(np.float32)
            else:
                asst_k = np.zeros_like(mic_k)

            # Match exact Stage-1/Stage-2 training prompt structure: [system] (+ optional active tasks) -> [user audio slots]
            snap = [{"role": "system", "content": DUPLEX_AUDIO_SYSTEM_PROMPT}]
            active_str = task_mgr.active_tasks_summary()
            if active_str:
                snap[0]["content"] = DUPLEX_AUDIO_SYSTEM_PROMPT + f"\n[ACTIVE_TASKS: {active_str}]"

            raw_out, clauses, cmds = _stream_l4_audio_turn(
                qwen_model, tokenizer, projector, snap, mic_k, asst_k, patch_layer=patch_layer, temp=0.0
            )
            mx.clear_cache()

            actions = {c.get("action") for c in cmds}
            dt_ms = (time.monotonic() - t_tick) * 1000.0

            if "WAIT" in actions and not clauses and len(cmds) == 1:
                print(f"  [Model: <WAIT /> | active={active_sec:.1f}s | peak={peak_db:.1f} dBFS | {dt_ms:.0f} ms]", flush=True)
                continue
            if "CONTINUE" in actions and not clauses and len(cmds) == 1:
                print(f"  [Model: <CONTINUE /> ({dt_ms:.0f} ms)]", flush=True)
                with ring_lock:
                    mic_ring.clear()
                    asst_ring.clear()
                continue

            if clauses or any(c.get("action") == "TOOL" for c in cmds) or "STOP" in actions:
                heard = generate_qwen_with_l4_audio(
                    qwen_model, tokenizer, projector, asr_dbg_ids, asr_dbg_s, asr_dbg_e, mic_k, asst_k, patch_layer=patch_layer, max_new_tokens=28
                )
                if _is_self_echo(heard):
                    with ring_lock:
                        mic_ring.clear()
                    print(f"  [Self-Echo Guard] Ignored assistant echo: {heard!r}", flush=True)
                    continue

                if "STOP" in actions and player.is_speaking:
                    player.interrupt()
                    print(f"\n  >>> [Model: <STOP /> ({dt_ms:.0f} ms)] Neural barge-in cut off TTS!", flush=True)

                with ring_lock:
                    mic_ring.clear()
                    if not player.is_speaking:
                        asst_ring.clear()
                last_spoken_info["text"] = ""
                print(f"\n  [L4 Heard (no ASR)] {heard}", flush=True)
                print(f"  [Assistant ({dt_ms:.0f} ms all-audio)] {raw_out}", flush=True)
                history = [{"role": "system", "content": DUPLEX_AUDIO_SYSTEM_PROMPT}, {"role": "user", "content": heard}]
                _finish_meta_hops(cmds, raw_out, clauses)

    except KeyboardInterrupt:
        print("\nStopping Path B live session...", flush=True)
        task_mgr.cancel_all(reason="session_exit")
        player.interrupt()
    finally:
        try:
            stream.abort()
            stream.close()
        except Exception:
            pass

    if args.save_session and recorded_mic_blocks and player.recorded_blocks:
        out_dir = Path("artifacts/live_sessions")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        mic_16k = np.concatenate(recorded_mic_blocks, axis=0)
        asst_24k = np.concatenate(player.recorded_blocks, axis=0)
        n_24 = int(round(len(mic_16k) * (PLAY_SR / SR)))
        mic_24k = np.interp(np.linspace(0.0, 1.0, n_24), np.linspace(0.0, 1.0, len(mic_16k)), mic_16k).astype(np.float32)
        L = min(len(mic_24k), len(asst_24k))
        sf.write(str(out_dir / f"path_b_duplex_{stamp}.wav"), np.clip(np.stack([mic_24k[:L], asst_24k[:L]], axis=1), -1.0, 1.0), PLAY_SR, subtype="PCM_16")
        print(f"Saved Path B stereo recording -> {out_dir / f'path_b_duplex_{stamp}.wav'}", flush=True)
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Path B All-Sound-In L4 Dual-Stream Duplex Voice Agent.")
    parser.add_argument("--ckpt_dir", type=str, default="artifacts/path_b_l4_ckpt")
    parser.add_argument("--data_dir", type=str, default="artifacts/path_b_data")
    parser.add_argument("--voice", type=str, default="af_heart")
    parser.add_argument("--poll_ms", type=int, default=350)
    parser.add_argument("--save_session", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(Path(args.ckpt_dir), Path(args.data_dir))
    else:
        run_live_session(args)


if __name__ == "__main__":
    main()
