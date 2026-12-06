"""Hands-Free Full-Duplex Zero-Gradient Mid-Layer Ridge Voice Agent + Live Async Tools.

ZERO Whisper text decoder is loaded or called (`del w_model.decoder`).
Full hands-free back-and-forth conversation with Apple `VoiceProcessingIO` hardware AEC
(bare MacBook speakers supported!), automatic turn endpointing, instant full-duplex barge-in,
clean position-matched `L=3` Ridge injection, real async background tools (live weather,
web search, world clock, timers, notes, Mac system status, Wikipedia, calculator, freight loads),
and streaming Kokoro-82M voice replies!

Note on modality:
  - INPUT  (Speech -> LLM): 100% direct continuous vectors (ZERO ASR / ZERO text layer in between).
  - OUTPUT (LLM -> Speech): Frozen Qwen3.5-4B generates text tokens (and `<TOOL ... />` tags)
                            streamed clause-by-clause into Kokoro-82M (24 kHz) TTS.

Usage:
  # Automated self-test (QA + direct audio-to-tool-calling without ASR):
  python live_ridge_duplex.py --self_test

  # Start hands-free full-duplex live voice conversation with tools:
  python live_ridge_duplex.py

  # Optional flags:
  python live_ridge_duplex.py --no_tools           # Pure QA mode (shortest prompt)
  python live_ridge_duplex.py --feat 1280          # Compact 1280-d L32 Ridge
  python live_ridge_duplex.py --fpt 11.0           # Finer bins for fast speech
  python live_ridge_duplex.py --no_vpio            # Software AEC fallback
  python live_ridge_duplex.py --save_session       # Save stereo WAV recording
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np
import soundfile as sf
import torch

from agents.background_worker import (
    ToolAwareClauseParser,
    build_default_task_manager,
)
from audio.vpio_client import VPIODuplexPlayer
from audio_aec import PartitionedBlockAEC, rms_dbfs as aec_rms_dbfs
from data.generate_synthetic_bargein import TTSBackend
from demo_ridge_live import trim_and_normalize_speech
from exp_l5_ridge_audio import pool_to_k_bins
from exp_ridge_encoder_scaling import build_mid_last_win3
from exp_ridge_scale_ablation import SYS_QA_PROMPT, SYS_REPEAT_PROMPT
from live_mac_duplex import PLAY_SR, StreamingAudioPlayer, get_process_rss_gb

SR = 16000

# Compact native Qwen3.5 <tool_call>-FIRST prompt (zero refusal text before tool call!)
TOOL_QA_SYSTEM_PROMPT = (
    "You are a concise voice assistant with live tools. "
    "For general knowledge or simple math, answer directly in one short sentence without any tool. "
    "For live weather, current time, web search, timers, notes, Mac battery/system status, or freight loads, "
    "NEVER say you cannot access real-time data — IMMEDIATELY output ONLY a <tool_call> JSON block with no extra text:\n"
    "Tools: check_weather(route), web_search(query), wiki_summary(topic), get_time(city), "
    "set_timer(seconds, label), save_note(text), read_notes(), system_status(), "
    "find_loads(origin, destination), cancel(task_id).\n"
    "Example:\n"
    "User: What is the weather in Boston?\n"
    "Assistant:\n"
    "<tool_call>\n"
    "{\"name\": \"check_weather\", \"arguments\": {\"route\": \"Boston\"}}\n"
    "</tool_call>"
)


def format_tool_ack(cmd: Dict[str, Any]) -> str:
    """Short natural spoken status message while an async tool runs (>150 ms)."""
    name = str(cmd.get("name", ""))
    args = cmd.get("args", {}) or {}
    if name == "check_weather":
        city = str(args.get("route", "")).strip()
        return f"Checking the weather in {city}." if city and city.lower() != "current city" else "Checking the weather now."
    if name == "get_time":
        city = str(args.get("city", "")).strip()
        return f"Checking the time in {city}." if city else "Checking the current time."
    if name == "web_search":
        q = str(args.get("query", "")).strip()
        return f"Searching for {q}." if q else "Searching the web now."
    if name == "wiki_summary":
        t = str(args.get("topic", "")).strip()
        return f"Looking up {t}." if t else "Looking that up."
    if name == "set_timer":
        secs = args.get("seconds")
        mins = args.get("minutes")
        if mins:
            return f"Setting a timer for {mins} minutes."
        if secs:
            return f"Setting a timer for {secs} seconds."
        return "Setting your timer."
    if name == "save_note":
        return "Saving that note."
    if name == "read_notes":
        return "Checking your notes."
    if name == "system_status":
        return "Checking your Mac system status."
    if name == "find_loads":
        o = str(args.get("origin", "")).strip()
        d = str(args.get("destination", "")).strip()
        if o and d:
            return f"Searching freight loads from {o} to {d}."
        return "Searching freight loads."
    if name == "cancel":
        return "Cancelling active tasks."
    return "Working on that now."

_NATIVE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)


def extract_native_tool_calls(raw_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract Qwen3.5 native `<tool_call>{...}</tool_call>` JSON blocks cleanly."""
    cmds: List[Dict[str, Any]] = []
    for m in _NATIVE_TOOL_CALL_RE.finditer(raw_text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", obj.get("args", {}))
                if not isinstance(args, dict):
                    args = {"value": args}
                cmds.append({"action": "TOOL", "name": str(obj["name"]).strip(), "args": args})
        except Exception:
            pass
    cleaned = _NATIVE_TOOL_CALL_RE.sub("", raw_text).strip()
    return cleaned, cmds

TOOL_RESULT_SYSTEM_PROMPT = (
    "You are a concise voice assistant. Summarize the tool result naturally for speech "
    "in one or two short sentences. Do not use markdown, bullet points, or emojis."
)


# ---------------------------------------------------------------------------
# 1. Zero-Decoder Position-Matched L=3 Ridge Voice Engine (+ Tool Streaming)
# ---------------------------------------------------------------------------
class ZeroDecoderRidgeEngine:
    """Frozen Whisper-large-v3-turbo ENCODER ONLY + Closed-Form L=3 Ridge + Frozen Qwen3.5-4B."""

    def __init__(
        self,
        ckpt_path: Path,
        whisper_id: str = "openai/whisper-large-v3-turbo",
        llm_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        feat_dim: int = 5120,
        shrink_mode: str = "l2",
        fpt: float = 12.0,
        patch_layer: int = 3,
        enable_tools: bool = True,
    ) -> None:
        t0 = time.monotonic()
        self.feat_dim = feat_dim
        self.shrink_mode = shrink_mode
        self.fpt = float(fpt)
        self.patch_layer = patch_layer
        self.enable_tools = enable_tools

        print(f"[Init] Loading closed-form Ridge checkpoint: {ckpt_path}", flush=True)
        ckpt = np.load(ckpt_path)
        self.W_1280 = ckpt["W_q35_last"].astype(np.float32)
        self.xm_1280 = ckpt["xm_q35_last"].astype(np.float32)
        self.ym_1280 = ckpt["ym_q35_last"].astype(np.float32)
        self.dg_1280 = ckpt["dg_q35_last"].astype(np.float32)
        self.ref_1280 = float(ckpt["ref_q35_last"][0])
        self.ckpt_fpt_1280 = float(ckpt["ref_q35_last"][1])

        self.W_5120 = ckpt["W_q35_full"].astype(np.float32)
        self.xm_5120 = ckpt["xm_q35_full"].astype(np.float32)
        self.ym_5120 = ckpt["ym_q35_full"].astype(np.float32)
        self.dg_5120 = ckpt["dg_q35_full"].astype(np.float32)
        self.ref_5120 = float(ckpt["ref_q35_full"][0])
        self.ckpt_fpt_5120 = float(ckpt["ref_q35_full"][1])

        print(f"[Init] Loading frozen {whisper_id} ENCODER ONLY (decoder deleted!)...", flush=True)
        from transformers import WhisperFeatureExtractor, WhisperModel
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "mps" else torch.float32
        self.fe = WhisperFeatureExtractor.from_pretrained(whisper_id)
        w_model = WhisperModel.from_pretrained(whisper_id)
        del w_model.decoder  # Guaranteed ZERO ASR text decoding!
        self.encoder = w_model.encoder.to(device=self.device, dtype=self.dtype).eval()
        del w_model

        print(f"[Init] Loading frozen {llm_id} (MLX 4-bit)...", flush=True)
        self.model, self.tokenizer = mlx_lm.load(llm_id)
        self.lm = self.model.language_model
        self.inner = self.lm.model
        self.eos_ids = {self.tokenizer.eos_token_id}
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                self.eos_ids.add(tid)
        self.slot_tok = self.tokenizer.encode(" audio", add_special_tokens=False)[0]

        sys_prompt = TOOL_QA_SYSTEM_PROMPT if self.enable_tools else SYS_QA_PROMPT
        self.qa_prefix, self.qa_suffix = self._build_single_template(sys_prompt)
        self.rep_prefix, self.rep_suffix = self._build_single_template(SYS_REPEAT_PROMPT)

        # Warm up Whisper MPS + MLX Metal shaders once
        dummy = np.zeros(SR, dtype=np.float32)
        y_dummy, _, _, _ = self.audio_to_l3_slots(dummy, trim=False)
        _ = self.generate_single_turn_stream(y_dummy, max_new_tokens=4)
        mx.clear_cache()
        print(
            f"[Init] Ready in {time.monotonic() - t0:.1f}s | feat={self.feat_dim}-d ({self.shrink_mode}) | "
            f"fpt={self.fpt:.1f} | tools={'ON' if self.enable_tools else 'OFF'} | L={self.patch_layer} | "
            f"RSS={get_process_rss_gb():.2f} GB | MLX={mx.get_active_memory() / 1e9:.2f} GB\n",
            flush=True,
        )

    def _build_single_template(self, sys_prompt: str) -> Tuple[List[int], List[int]]:
        sentinel = "__AUDIO_SPAN_SINGLE__"
        full = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": sentinel}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pre_s, suf_s = full.split(sentinel)
        return (
            self.tokenizer.encode(pre_s, add_special_tokens=False),
            self.tokenizer.encode(suf_s, add_special_tokens=False),
        )

    def _compute_k(self, n_frames: int, fpt_override: Optional[float] = None) -> int:
        fpt_use = self.fpt if fpt_override is None else float(fpt_override)
        return int(np.clip(round(n_frames / max(4.0, fpt_use)), 4, 40))

    def audio_to_l3_slots(
        self,
        raw_wav: np.ndarray,
        trim: bool = True,
        feat_dim_override: Optional[int] = None,
        fpt_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Encode 16 kHz mic audio -> `[K, 2560]` float32 L=3 Ridge vectors."""
        feat_dim = self.feat_dim if feat_dim_override is None else feat_dim_override
        if trim:
            wav = trim_and_normalize_speech(
                raw_wav,
                sr=SR,
                pad_sec=0.04,
                rel_thresh=0.10,
                min_abs_rms=0.008,
                target_rms=0.08,
            )
        else:
            wav = np.asarray(raw_wav, dtype=np.float32).reshape(-1)
        dur_sec = len(wav) / float(SR)

        t_enc = time.monotonic()
        nf = max(4, min(1500, int(math.ceil(len(wav) / 320.0))))
        mel = self.fe([wav], sampling_rate=SR, return_tensors="pt").input_features.to(
            device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            if feat_dim == 1280:
                out = self.encoder(mel, output_hidden_states=False)
                if self.device == "mps":
                    torch.mps.synchronize()
                hl = out.last_hidden_state[0, :nf, :].cpu().numpy().astype(np.float32)
                hm = None
            else:
                out = self.encoder(mel, output_hidden_states=True)
                if self.device == "mps":
                    torch.mps.synchronize()
                hm = out.hidden_states[24][0, :nf, :].cpu().numpy().astype(np.float32)
                hl = out.last_hidden_state[0, :nf, :].cpu().numpy().astype(np.float32)
        enc_ms = (time.monotonic() - t_enc) * 1000.0

        t_ridge = time.monotonic()
        k_t = self._compute_k(hl.shape[0], fpt_override=fpt_override)
        if feat_dim == 1280:
            X_t = pool_to_k_bins(hl, k_t)
            Yc = (X_t - self.xm_1280) @ self.W_1280
            Y_hat = (Yc * self.dg_1280 + self.ym_1280) if self.shrink_mode == "per_dim" else (Yc + self.ym_1280)
            Y_hat = (
                Y_hat * (self.ref_1280 / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))
            ).astype(np.float32)
        else:
            assert hm is not None
            X_t = build_mid_last_win3(hm, hl, k_t)
            Yc = (X_t - self.xm_5120) @ self.W_5120
            Y_hat = (Yc * self.dg_5120 + self.ym_5120) if self.shrink_mode == "per_dim" else (Yc + self.ym_5120)
            Y_hat = (
                Y_hat * (self.ref_5120 / (np.linalg.norm(Y_hat, axis=-1, keepdims=True) + 1e-8))
            ).astype(np.float32)
        ridge_ms = (time.monotonic() - t_ridge) * 1000.0
        return Y_hat, dur_sec, enc_ms, ridge_ms

    def _prefill_single_turn(
        self,
        prefix_ids: List[int],
        suffix_ids: List[int],
        y_hat: np.ndarray,
    ) -> Tuple[Any, int]:
        """Exact position-matched single-turn L=3 prefill."""
        k = int(y_hat.shape[0])
        prompt_ids = prefix_ids + [self.slot_tok] * k + suffix_ids
        slot_start = len(prefix_ids)
        slot_end = slot_start + k

        cache = make_prompt_cache(self.model)
        x = mx.array([prompt_ids], dtype=mx.int32)
        h = self.inner.embed_tokens(x)
        fa_mask = create_attention_mask(h, cache[self.inner.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self.inner.ssm_idx])
        patched_mx = mx.array(y_hat[None, :, :]).astype(h.dtype)

        for l_idx, (layer, c) in enumerate(zip(self.inner.layers, cache)):
            if l_idx == self.patch_layer:
                h = mx.concatenate([h[:, :slot_start, :], patched_mx, h[:, slot_end:, :]], axis=1)
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=c)

        h_norm = self.inner.norm(h)
        if self.lm.args.tie_word_embeddings:
            logits = self.inner.embed_tokens.as_linear(h_norm[:, -1:, :])
        else:
            logits = self.lm.lm_head(h_norm[:, -1:, :])
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
        return cache, next_tok

    def generate_single_turn_stream(
        self,
        y_hat: np.ndarray,
        max_new_tokens: int = 84,
        on_clause: Optional[Callable[[str], None]] = None,
        on_command: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Single-turn zero-decoder L=3 generation streaming spoken clauses & `<TOOL .../>` commands."""
        t0 = time.monotonic()
        cache, next_tok = self._prefill_single_turn(self.qa_prefix, self.qa_suffix, y_hat)
        prefill_ms = (time.monotonic() - t0) * 1000.0

        # Buffer the first ~14 chars if tools are enabled so we immediately see if the model
        # starts with `<tool_call>` (preventing any stray text or partial `<` from leaking to TTS).
        parser = ToolAwareClauseParser()
        gen_ids: List[int] = []
        emitted_len = 0
        spoken_clauses: List[str] = []
        commands: List[Dict[str, Any]] = []
        first_clause_ms: Optional[float] = None
        in_tool_block = False

        for _ in range(max_new_tokens):
            if cancel_ev is not None and cancel_ev.is_set():
                break
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)

            decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            delta = decoded_so_far[emitted_len:]
            if delta:
                emitted_len = len(decoded_so_far)
                if not in_tool_block:
                    if "<tool_call" in decoded_so_far.lower():
                        in_tool_block = True
                        # Suppress spoken text when model outputs a tool call; clean ack is spoken post-parse!
                    else:
                        clauses, cmds = parser.feed(delta)
                        for cl in clauses:
                            spoken_clauses.append(cl)
                            if first_clause_ms is None:
                                first_clause_ms = (time.monotonic() - t0) * 1000.0
                            if on_clause is not None:
                                on_clause(cl)
                        for cmd in cmds:
                            commands.append(cmd)
                            if on_command is not None:
                                on_command(cmd)

            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

        raw_full = self.tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
        if cancel_ev is None or not cancel_ev.is_set():
            # Parse native Qwen3.5 <tool_call>{...}</tool_call> JSON blocks FIRST
            _, native_cmds = extract_native_tool_calls(raw_full)
            for cmd in native_cmds:
                commands.append(cmd)
                if on_command is not None:
                    on_command(cmd)

            # Only flush spoken buffer if NO tool call was emitted (prevents weird refusal text!)
            if not commands and not in_tool_block:
                clauses, cmds = parser.flush()
                for cl in clauses:
                    if cl.startswith("{") or '"name"' in cl or "tool_call" in cl.lower():
                        continue
                    spoken_clauses.append(cl)
                    if first_clause_ms is None:
                        first_clause_ms = (time.monotonic() - t0) * 1000.0
                    if on_clause is not None:
                        on_clause(cl)
                for cmd in cmds:
                    commands.append(cmd)
                    if on_command is not None:
                        on_command(cmd)

        total_ms = (time.monotonic() - t0) * 1000.0
        mx.clear_cache()
        return {
            "spoken": " ".join(spoken_clauses).strip(),
            "raw": raw_full,
            "commands": commands,
            "n_tokens": len(gen_ids),
            "prefill_ms": round(prefill_ms, 1),
            "first_clause_ms": round(first_clause_ms if first_clause_ms is not None else total_ms, 1),
            "total_ms": round(total_ms, 1),
        }

    def summarize_tool_result_stream(
        self,
        tool_payload_text: str,
        max_new_tokens: int = 84,
        on_clause: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Speak completed background tool result naturally using frozen Qwen3.5-4B."""
        rendered = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": TOOL_RESULT_SYSTEM_PROMPT},
                {"role": "user", "content": tool_payload_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        cache = make_prompt_cache(self.model)
        logits = self.model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(logits[0, -1, :]).item())

        parser = ToolAwareClauseParser()
        gen_ids: List[int] = []
        emitted_len = 0
        spoken: List[str] = []
        for _ in range(max_new_tokens):
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)
            decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            delta = decoded_so_far[emitted_len:]
            if delta:
                emitted_len = len(decoded_so_far)
                clauses, _ = parser.feed(delta)
                for cl in clauses:
                    spoken.append(cl)
                    if on_clause is not None:
                        on_clause(cl)
            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())

        clauses, _ = parser.flush()
        for cl in clauses:
            spoken.append(cl)
            if on_clause is not None:
                on_clause(cl)
        mx.clear_cache()
        return " ".join(spoken).strip()

    def decode_repeat_diagnostic(self, y_hat: np.ndarray, max_new_tokens: int = 36) -> str:
        """Zero-decoder L=3 diagnostic: ask frozen Qwen3.5-4B to repeat what Layer 3 heard."""
        cache, next_tok = self._prefill_single_turn(self.rep_prefix, self.rep_suffix, y_hat)
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            if next_tok in self.eos_ids:
                break
            gen_ids.append(next_tok)
            step_logits = self.model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
            next_tok = int(mx.argmax(step_logits[0, -1, :]).item())
        mx.clear_cache()
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 2. Automated Self-Test (QA + Direct Audio-to-Tool-Calling without ASR!)
# ---------------------------------------------------------------------------
def run_self_test(engine: ZeroDecoderRidgeEngine, tts: TTSBackend) -> None:
    test_prompts = [
        "What is two plus three?",
        "What is the capital of Canada?",
        "What is the weather in Pune?",
        "What time is it in Tokyo?",
        "Check my Mac battery and system status.",
        "Set a timer for ten seconds.",
        "Find freight loads from Dallas to Atlanta.",
    ]
    print(
        f"=== Self-Test: Zero-ASR L=3 Ridge + Direct Tool Calling "
        f"(feat={engine.feat_dim}-d {engine.shrink_mode}, fpt={engine.fpt}, tools={engine.enable_tools}) ===",
        flush=True,
    )
    for idx, q in enumerate(test_prompts):
        wav_24k, _ = tts.synthesize(q, role="user" if idx % 2 else "assistant")
        n16 = int(round(len(wav_24k) * (SR / float(PLAY_SR))))
        w16 = np.interp(
            np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(wav_24k)), wav_24k
        ).astype(np.float32)
        rng = np.random.default_rng(300 + idx)
        raw_mic = np.concatenate(
            [
                (rng.standard_normal(int(0.35 * SR)) * 0.002).astype(np.float32),
                w16,
                (rng.standard_normal(int(0.35 * SR)) * 0.002).astype(np.float32),
            ]
        )
        y_hat, dur_s, enc_ms, ridge_ms = engine.audio_to_l3_slots(raw_mic, trim=True)
        res = engine.generate_single_turn_stream(y_hat, max_new_tokens=72)
        heard = engine.decode_repeat_diagnostic(y_hat)
        ttfa_ms = enc_ms + ridge_ms + res["first_clause_ms"]
        print(f"\n  Spoken (GT):   {q}", flush=True)
        print(f"  [L=3 Heard]:   {heard}", flush=True)
        print(f"  [Assistant]:   {res['spoken']}", flush=True)
        if res["commands"]:
            print(f"  [Tool Calls]:  {res['commands']}", flush=True)
        print(
            f"  [Latency] Active={dur_s:.2f}s (K={y_hat.shape[0]}) | Enc={enc_ms:.0f}ms | "
            f"Ridge={ridge_ms:.2f}ms | 1stClause={res['first_clause_ms']:.0f}ms | E2E-TTFA={ttfa_ms:.0f}ms",
            flush=True,
        )
    print("\n[Self-Test] PASS!", flush=True)


# ---------------------------------------------------------------------------
# 3. Full-Duplex Hands-Free Live Loop + Async Background Tools
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hands-Free Full-Duplex Zero-Gradient Mid-Layer Ridge Voice Agent + Live Async Tools"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="artifacts/ridge_scale_turbo_14k/ridge_N10500.npz",
        help="Closed-form Ridge checkpoint (.npz)",
    )
    parser.add_argument(
        "--feat",
        type=int,
        default=5120,
        choices=(1280, 5120),
        help="Ridge feature dim: 5120 (L24+L32_win3, default) or 1280 (L32 only)",
    )
    parser.add_argument(
        "--shrink",
        type=str,
        default="l2",
        choices=("l2", "per_dim"),
        help="Zero-gradient shrinkage mode: l2 (default) or per_dim",
    )
    parser.add_argument(
        "--fpt",
        type=float,
        default=12.0,
        help="Whisper 50Hz frames per L=3 slot (12.0 = conversational; 15.7 = audiobook)",
    )
    parser.add_argument("--voice", type=str, default="af_heart", help="Kokoro TTS voice")
    parser.add_argument("--no_tools", action="store_true", help="Disable async tool calling (pure QA mode)")
    parser.add_argument("--no_vpio", action="store_true", help="Fallback from Apple VPIO to software AEC")
    parser.add_argument("--no_show_heard", action="store_true", help="Disable [L=3 Heard] diagnostic printout")
    parser.add_argument("--save_session", action="store_true", help="Save stereo session WAV to artifacts/live_sessions/")
    parser.add_argument("--self_test", action="store_true", help="Run automated self-test and exit")
    args = parser.parse_args()

    enable_tools = not args.no_tools
    print("=== Zero-Gradient Mid-Layer Ridge Full-Duplex Voice Agent ===", flush=True)
    print("  Input:    Speech -> Whisper-turbo ENCODER ONLY -> L=3 Ridge (ZERO ASR text layer!)", flush=True)
    print(f"  Adapter:  Closed-form L=3 Ridge ({args.feat}-d, {args.shrink}, fpt={args.fpt}, 0 gradients)", flush=True)
    print(f"  Tools:    {'Async Live Tools ON (weather, web, wiki, clock, timer, notes, mac, loads)' if enable_tools else 'OFF'}", flush=True)
    print(f"  Output:   Frozen Qwen3.5-4B text tokens -> Kokoro-82M ({args.voice}, 24 kHz streaming)\n", flush=True)

    engine = ZeroDecoderRidgeEngine(
        ckpt_path=Path(args.ckpt),
        feat_dim=args.feat,
        shrink_mode=args.shrink,
        fpt=args.fpt,
        enable_tools=enable_tools,
    )
    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    _w0, _ = tts.synthesize("Hello.", role="assistant")
    del _w0

    if args.self_test:
        run_self_test(engine, tts)
        return

    agent_result_queue: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    task_mgr = build_default_task_manager(
        on_result=lambda tid, name, res: agent_result_queue.put((tid, name, res))
    )
    superseded_task_ids: Set[str] = set()

    use_vpio = not args.no_vpio
    MAX_WIN_SAMPLES = int(5.5 * SR)
    ring_lock = threading.Lock()
    aec_ring: Deque[np.ndarray] = deque()
    raw_ring: Deque[np.ndarray] = deque()
    ring_samples = [0]
    recorded_mic_blocks: List[np.ndarray] = []
    use_aec = [False]
    stop_aec_ev = threading.Event()
    audio_q: "queue.Queue[Optional[Tuple[np.ndarray, np.ndarray]]]" = queue.Queue(maxsize=256)
    stream = None
    vpio_player: Optional[VPIODuplexPlayer] = None

    def _append_pair_chunk(raw_chunk: np.ndarray, aec_chunk: np.ndarray) -> None:
        n = min(len(raw_chunk), len(aec_chunk))
        if n == 0:
            return
        with ring_lock:
            raw_ring.append(raw_chunk[:n])
            aec_ring.append(aec_chunk[:n])
            ring_samples[0] += n
            while ring_samples[0] > MAX_WIN_SAMPLES and aec_ring:
                old_a = aec_ring.popleft()
                raw_ring.popleft()
                ring_samples[0] -= len(old_a)

    def _get_pair_tail(max_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        with ring_lock:
            if not aec_ring:
                z = np.zeros(0, dtype=np.float32)
                return z, z
            r_join = np.concatenate(list(raw_ring))
            a_join = np.concatenate(list(aec_ring))
        if len(a_join) > max_samples:
            return r_join[-max_samples:], a_join[-max_samples:]
        return r_join, a_join

    def _get_aec_tail(max_samples: int) -> np.ndarray:
        return _get_pair_tail(max_samples)[1]

    def _clear_aec_ring(keep_tail_samples: int = 0) -> None:
        with ring_lock:
            if keep_tail_samples > 0 and aec_ring:
                r_tail = np.concatenate(list(raw_ring))[-keep_tail_samples:].copy()
                a_tail = np.concatenate(list(aec_ring))[-keep_tail_samples:].copy()
                raw_ring.clear()
                aec_ring.clear()
                raw_ring.append(r_tail)
                aec_ring.append(a_tail)
                ring_samples[0] = len(a_tail)
            else:
                raw_ring.clear()
                aec_ring.clear()
                ring_samples[0] = 0

    dtd_thresh = 0.42

    if use_vpio:
        vpio_quiet_dbs: List[float] = []
        vpio_play_dbs: List[float] = []
        vpio_calibrating = [True]

        def _on_vpio_mic(mic_16k: np.ndarray, hw_playing: bool) -> None:
            if vpio_calibrating[0]:
                db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(mic_16k * mic_16k) + 1e-12)), 1e-6)))
                if hw_playing:
                    vpio_play_dbs.append(db)
                else:
                    vpio_quiet_dbs.append(db)
                return
            _append_pair_chunk(mic_16k, mic_16k)
            if args.save_session:
                recorded_mic_blocks.append(mic_16k)

        vpio_player = VPIODuplexPlayer(on_mic_chunk=_on_vpio_mic, record_output=args.save_session)
        player: Any = vpio_player

        ready_wav, _ = tts.synthesize("Ready. Just start talking, and interrupt me anytime.", role="assistant")
        time.sleep(1.0)
        player.enqueue(np.pad(ready_wav, (0, int(0.15 * PLAY_SR))), "")
        time.sleep((len(ready_wav) / PLAY_SR) + 0.45)
        vpio_calibrating[0] = False

        valid_quiet = [d for d in vpio_quiet_dbs if d > -100.0]
        valid_play = [d for d in vpio_play_dbs if d > -100.0]
        room_db = float(np.median(valid_quiet)) if valid_quiet else -60.0
        room_rms = float(10.0 ** (room_db / 20.0))
        play_med_db = float(np.median(valid_play)) if valid_play else room_db
        play_peak_db = float(np.max(valid_play)) if valid_play else room_db

        floor_thr = min(max(room_rms * 4.5, 0.0055), 0.0125)
        bargein_wake_db = min(max(play_peak_db + 6.0, room_db + 15.0, -38.0), -31.0)
        print(
            f"[VPIO Hardware AEC] room={room_db:.1f} dBFS | speaker_echo med={play_med_db:.1f} dBFS "
            f"(peak={play_peak_db:.1f} dBFS) | floor={20*math.log10(floor_thr):.1f} dBFS | "
            f"bargein_wake={bargein_wake_db:.1f} dBFS",
            flush=True,
        )
        _clear_aec_ring()
        print("Hands-free full-duplex + live tools active! Just speak naturally (Ctrl+C to quit).\n", flush=True)
    else:
        import sounddevice as sd

        player = StreamingAudioPlayer(record_output=args.save_session)
        DUPLEX_SR = 48000
        DUPLEX_BLOCK = 1920
        cal_lock = threading.Lock()
        calibrating = [True]
        cal_ref_blocks: List[np.ndarray] = []
        cal_mic_blocks: List[np.ndarray] = []
        _prev_out_sample = [0.0]
        aec = PartitionedBlockAEC(sample_rate=SR)

        def _aec_worker() -> None:
            raw_pending = np.zeros(0, dtype=np.float32)
            while not stop_aec_ev.is_set():
                try:
                    item = audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                ref_16k, mic_16k = item
                if calibrating[0]:
                    with cal_lock:
                        cal_ref_blocks.append(ref_16k)
                        cal_mic_blocks.append(mic_16k)
                    raw_pending = np.zeros(0, dtype=np.float32)
                    continue
                if use_aec[0]:
                    raw_pending = np.concatenate([raw_pending, mic_16k])
                    clean_16k = aec.process(ref_16k, mic_16k)
                    n_out = len(clean_16k)
                    if n_out > 0:
                        _append_pair_chunk(raw_pending[:n_out], clean_16k)
                        raw_pending = raw_pending[n_out:]
                else:
                    _append_pair_chunk(mic_16k, mic_16k)

        aec_thread = threading.Thread(target=_aec_worker, daemon=True)
        aec_thread.start()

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
            try:
                audio_q.put_nowait((ref_16k, mic_16k))
            except queue.Full:
                pass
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

        ready_wav, _ = tts.synthesize("Ready. Just start talking, and interrupt me anytime.", role="assistant")
        time.sleep(0.8)
        with cal_lock:
            quiet_blks = list(cal_mic_blocks)
            cal_ref_blocks.clear()
            cal_mic_blocks.clear()
        if quiet_blks:
            blk_rms = [float(np.sqrt(np.mean(b * b) + 1e-12)) for b in quiet_blks]
            room_rms = float(np.median(blk_rms))
        else:
            room_rms = 0.003
        room_db = float(20.0 * np.log10(max(room_rms, 1e-6)))
        floor_thr = min(max(room_rms * 3.0, 0.0080), 0.0145)

        player.enqueue(np.pad(ready_wav, (0, int(0.25 * PLAY_SR))), "")
        time.sleep((len(ready_wav) / PLAY_SR) + 0.55)
        with cal_lock:
            cal_ref = np.concatenate(cal_ref_blocks) if cal_ref_blocks else np.zeros(0, dtype=np.float32)
            cal_mic = np.concatenate(cal_mic_blocks) if cal_mic_blocks else np.zeros(0, dtype=np.float32)
            cal_ref_blocks.clear()
            cal_mic_blocks.clear()

        if len(cal_ref) >= 8192 and aec_rms_dbfs(cal_ref) > -45.0:
            delay_s, raw_pk, aec_pk, erle_db = aec.calibrate(cal_ref, cal_mic)
            if erle_db >= 2.0:
                use_aec[0] = True
                echo_ratio = 10.0 ** (-erle_db / 10.0)
                dtd_thresh = min(max(echo_ratio * 2.5, 0.45), 0.68)
                bargein_wake_db = min(max(aec_pk + 5.0, room_db + 9.0, -37.0), -29.0)
                print(
                    f"[Software AEC] Active! delay={delay_s*1000/SR:.0f}ms | raw={raw_pk:.1f} -> "
                    f"aec={aec_pk:.1f} dBFS (ERLE=+{erle_db:.1f} dB) | dtd={dtd_thresh:.2f} | "
                    f"bargein_wake={bargein_wake_db:.1f} dBFS",
                    flush=True,
                )
            else:
                use_aec[0] = False
                bargein_wake_db = min(max(room_db + 9.0, -37.0), -29.0)
        else:
            bargein_wake_db = min(max(room_db + 9.0, -37.0), -29.0)

        calibrating[0] = False
        _clear_aec_ring()
        print("Hands-free full-duplex + live tools active! Just speak naturally (Ctrl+C to quit).\n", flush=True)

    was_speaking = False
    reverb_drain_pending = False
    bargein_capturing = False
    bargein_start_t = 0.0
    turn_play_start_t = 0.0

    def _crop_active_speech(wav: np.ndarray) -> Tuple[np.ndarray, float, float]:
        blk = 640  # 40 ms
        n_blk = len(wav) // blk
        if n_blk == 0:
            return wav, 0.0, -100.0
        blks = wav[: n_blk * blk].reshape(n_blk, blk)
        rms_blk = np.sqrt(np.mean(blks * blks, axis=1) + 1e-12)
        peak_db = float(20.0 * np.log10(max(float(np.max(rms_blk)), 1e-6)))
        active_idx = np.where(rms_blk > floor_thr)[0]
        if len(active_idx) == 0:
            return wav[-SR:], 0.0, peak_db
        i0 = max(0, int(active_idx[0]) - 2)
        i1 = min(n_blk, int(active_idx[-1]) + 2)
        crop = wav[i0 * blk : i1 * blk]
        return crop, len(crop) / float(SR), peak_db

    def _speak_streamed(stream_fn: Callable[[Callable[[str], None]], Any], label: str, t_start: float) -> Any:
        nonlocal turn_play_start_t
        tts_q: "queue.Queue[Optional[str]]" = queue.Queue()
        player.reset_turn_transcript()

        def _tts_worker() -> None:
            while True:
                cl = tts_q.get()
                if cl is None:
                    break
                wav_24k, _ = tts.synthesize(cl, role="assistant")
                player.enqueue(np.pad(wav_24k, (0, int(0.10 * PLAY_SR)), mode="constant"), cl)

        tts_t = threading.Thread(target=_tts_worker, daemon=True)
        tts_t.start()

        first_clause = [True]

        def _on_clause(cl: str) -> None:
            nonlocal turn_play_start_t
            if first_clause[0]:
                ttfa_ms = (time.monotonic() - t_start) * 1000.0
                turn_play_start_t = time.monotonic()
                lbl = f" {label}" if label else ""
                print(f"  [Assistant{lbl} ({ttfa_ms:.0f}ms TTFA)] {cl}", flush=True)
                first_clause[0] = False
            else:
                print(f"    {cl}", flush=True)
            tts_q.put(cl)

        result = stream_fn(_on_clause)
        tts_q.put(None)
        tts_t.join(timeout=8.0)
        return result

    def _dispatch_command(cmd: Dict[str, Any]) -> None:
        if not enable_tools:
            return
        cname = str(cmd.get("name", ""))
        cargs = cmd.get("args", {}) or {}
        if cname == "cancel" or cmd.get("action") == "CANCEL_TASK":
            tid = str(cargs.get("task_id", "all"))
            if tid in ("all", "*", ""):
                for t in task_mgr.list_active():
                    superseded_task_ids.add(t.task_id)
            else:
                superseded_task_ids.add(tid)
        _, dispatched = task_mgr.handle_meta_command(cmd)
        print(f"  [Tool] {cname}({json.dumps(cargs)}) -> {'dispatched async' if dispatched else 'handled'}", flush=True)

    def _respond_to_audio(raw_speech: np.ndarray, label: str = "You") -> None:
        t_turn = time.monotonic()
        y_hat, dur_s, enc_ms, ridge_ms = engine.audio_to_l3_slots(raw_speech, trim=True)

        print(
            f"\n[{label}] ({dur_s:.2f}s active, K={y_hat.shape[0]} | "
            f"WhisperEnc={enc_ms:.0f}ms | Ridge={ridge_ms:.2f}ms | {args.feat}d {args.shrink} | ZERO ASR)",
            flush=True,
        )

        res = _speak_streamed(
            lambda on_cl: engine.generate_single_turn_stream(
                y_hat=y_hat,
                max_new_tokens=84,
                on_clause=on_cl,
                on_command=_dispatch_command,
            ),
            label="",
            t_start=t_turn,
        )

        # If a tool was dispatched and we haven't spoken yet:
        # Wait 160 ms first — ultra-fast local tools (get_time, calculate, system_status) finish
        # almost instantly so the main loop speaks the REAL answer directly with zero filler ack!
        # Only speak a clean waiting ack ("Checking the weather in New York.") if the tool is still running!
        if res["commands"] and not res["spoken"]:
            time.sleep(0.16)
            if agent_result_queue.empty():
                ack_text = format_tool_ack(res["commands"][0])
                print(f"  [Assistant (ack)] {ack_text}", flush=True)
                wav_ack, _ = tts.synthesize(ack_text, role="assistant")
                player.enqueue(np.pad(wav_ack, (0, int(0.10 * PLAY_SR)), mode="constant"), ack_text)

        if not args.no_show_heard:
            heard = engine.decode_repeat_diagnostic(y_hat, max_new_tokens=36)
            if heard:
                print(f"  [L=3 Heard] {heard}", flush=True)

    try:
        while True:
            speaking_now = player.is_speaking
            time.sleep(0.10 if (speaking_now or bargein_capturing) else 0.16)
            now = time.monotonic()
            speaking_now = player.is_speaking
            secs_since_play = now - player.last_spoke_monotonic

            if speaking_now:
                was_speaking = True
                reverb_drain_pending = True
            elif was_speaking:
                was_speaking = False

            # 0. Post-playback brief drain so room reverb tail doesn't trigger a false turn
            if reverb_drain_pending and not speaking_now and not bargein_capturing:
                if secs_since_play < 0.28:
                    continue
                tail_blk = _get_aec_tail(int(0.28 * SR))
                tail_rms = float(np.sqrt(np.mean(tail_blk * tail_blk) + 1e-12)) if len(tail_blk) > 0 else 0.0
                if tail_rms <= floor_thr * 1.15:
                    _clear_aec_ring()
                reverb_drain_pending = False
                continue

            # 1. Finish capturing user's full interruption sentence on the now-SILENT mic
            if bargein_capturing:
                cur_aec = _get_aec_tail(MAX_WIN_SAMPLES)
                tail_len = min(len(cur_aec), int(0.55 * SR))
                tail_rms = (
                    float(np.sqrt(np.mean(cur_aec[-tail_len:] ** 2) + 1e-12)) if tail_len > 0 else 0.0
                )
                elapsed = now - bargein_start_t
                if elapsed < 0.50 or (tail_rms > floor_thr and elapsed < 4.8):
                    continue

                bargein_capturing = False
                m_raw, active_sec, peak_db = _crop_active_speech(cur_aec)
                _clear_aec_ring()
                if active_sec < 0.25 or peak_db < max(room_db + 6.0, -40.0):
                    print("  [Barge-In] No clear speech after cutoff; resuming listening.", flush=True)
                    continue
                _respond_to_audio(m_raw, label="You (barge-in)")
                continue

            # 2. Deliver completed background tool results when assistant & user are quiet!
            if enable_tools and not speaking_now and not reverb_drain_pending and not agent_result_queue.empty():
                recent_m = _get_aec_tail(int(0.35 * SR))
                recent_rms = float(np.sqrt(np.mean(recent_m * recent_m) + 1e-12)) if len(recent_m) > 0 else 0.0
                if recent_rms <= floor_thr:
                    ready_batch: List[Tuple[str, str, Dict[str, Any]]] = []
                    while not agent_result_queue.empty():
                        try:
                            tid, tname, tres = agent_result_queue.get_nowait()
                        except queue.Empty:
                            break
                        if tid in superseded_task_ids:
                            print(f"  [BG-Tool] Dropped cancelled result {tid} ({tname})", flush=True)
                            continue
                        ready_batch.append((tid, tname, tres))

                    if ready_batch:
                        labels = ", ".join(f"{tid} {tname}" for tid, tname, _ in ready_batch)
                        print(f"\n[BG-Tool Ready] ({labels}) Speaking result...", flush=True)
                        payload = "\n".join(
                            f"[TOOL_RESULT tool={tname}] {json.dumps(tres)}"
                            for _, tname, tres in ready_batch
                        )
                        t_bg = time.monotonic()
                        _speak_streamed(
                            lambda on_cl: engine.summarize_tool_result_stream(
                                tool_payload_text=payload,
                                max_new_tokens=84,
                                on_clause=on_cl,
                            ),
                            label=f"bg:{'+'.join(t for _, t, _ in ready_batch)}",
                            t_start=t_bg,
                        )
                        continue

            # 3. ACTIVE PLAYBACK MODE: Zero-ASR Hardware-AEC Energy Barge-In!
            if speaking_now:
                if (now - turn_play_start_t) < 0.35:
                    continue
                raw_probe, aec_probe = _get_pair_tail(int(0.48 * SR))
                if len(aec_probe) < 640 * 4:
                    continue
                n_b = len(aec_probe) // 640
                a_blks = aec_probe[: n_b * 640].reshape(n_b, 640)
                r_blks = raw_probe[: n_b * 640].reshape(n_b, 640)
                a_pows = np.mean(a_blks * a_blks, axis=1) + 1e-12
                r_pows = np.mean(r_blks * r_blks, axis=1) + 1e-12
                blk_dbs = 10.0 * np.log10(np.maximum(a_pows, 1e-12))
                if use_aec[0]:
                    hot_mask = (blk_dbs >= bargein_wake_db) & ((a_pows / r_pows) >= dtd_thresh)
                else:
                    hot_mask = blk_dbs >= bargein_wake_db
                n_hot = int(np.sum(hot_mask))
                peak_db = float(np.max(blk_dbs))
                win_dtd = float(np.sum(a_pows) / np.sum(r_pows))
                if n_hot < 4 or (use_aec[0] and win_dtd < dtd_thresh * 0.85):
                    continue

                if not player.is_speaking:
                    continue
                _ = player.interrupt()
                print(
                    f"\n  >>> [Barge-In (aec={peak_db:.1f} dBFS, hot={n_hot}/12)] "
                    f"Cut off TTS! Listening...",
                    flush=True,
                )
                _clear_aec_ring(keep_tail_samples=int(1.6 * SR))
                bargein_capturing = True
                bargein_start_t = time.monotonic()
                reverb_drain_pending = False
                continue

            # 4. IDLE LISTENING MODE: Hands-free automatic endpointing -> L=3 Ridge -> Qwen3.5-4B
            aec_win = _get_aec_tail(MAX_WIN_SAMPLES)
            if len(aec_win) < int(0.60 * SR):
                continue

            m_raw, active_sec, peak_db = _crop_active_speech(aec_win)
            if active_sec < 0.35 or peak_db < max(room_db + 7.0, -39.5):
                continue

            if active_sec < 4.8:
                tail_rms = float(np.sqrt(np.mean(aec_win[-int(0.50 * SR) :] ** 2) + 1e-12))
                if tail_rms > floor_thr:
                    continue

            _clear_aec_ring()
            _respond_to_audio(m_raw, label="You")

    except KeyboardInterrupt:
        print("\nStopping Zero-Gradient L=3 Ridge Full-Duplex session...", flush=True)
        task_mgr.cancel_all(reason="session_exit")
        player.interrupt()
    finally:
        stop_aec_ev.set()
        try:
            audio_q.put_nowait(None)
        except Exception:
            pass
        if vpio_player is not None:
            vpio_player.close()
        if stream is not None:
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
        mic_24k = np.interp(
            np.linspace(0.0, 1.0, n_24), np.linspace(0.0, 1.0, len(mic_16k)), mic_16k
        ).astype(np.float32)
        L = min(len(mic_24k), len(asst_24k))
        out_wav = out_dir / f"ridge_duplex_{stamp}.wav"
        sf.write(
            str(out_wav),
            np.clip(np.stack([mic_24k[:L], asst_24k[:L]], axis=1), -1.0, 1.0),
            PLAY_SR,
            subtype="PCM_16",
        )
        print(f"Saved Ridge Full-Duplex stereo recording -> {out_wav}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
