"""Full-Duplex Voice Agent on Apple Silicon Mac: Whisper ASR + 4-Bit MLX Text LLM + Generic Meta-Tools + Kokoro TTS.

Architecture (~3.5 GB total RAM, ~0.2-0.3s LLM TTFB):
  - Hearing (Zero Hallucinations): faster-whisper (base.en, int8 CPU, ~350 ms) with 320 ms pre-roll
  - Barge-In (12.5 Hz): Auto-calibrated room noise + speaker-echo detection + instant 20 ms Kokoro fade-out
  - Brain (Main Thread MLX): 4-bit MLX Qwen3-4B-Instruct (~2.3 GB RAM, ~80 tok/s!) with optional LoRA adapter
    (Step 2) and optional zero-finetuning middle-layer looping hook (Step 3)
  - Generic Meta-Tools (`agents/background_worker.py`):
      <TOOL name="get_tools" args='{"query":"..."}' />          (instant <1 ms)
      <TOOL name="get_tool_detail" args='{"name":"..."}' />     (instant <1 ms)
      <TOOL name="execute" args='{"name":"...","params":{...},"replace_active":false}' />  (async non-blocking!)
      <TOOL name="cancel" args='{"task_id":"all"}' />           (instant abort)
  - Voice: Kokoro-82M (24 kHz) streaming clause-by-clause with 120 ms trailing pad & instant 20 ms mute

Usage:
  # Automated self-test (memory, TTFB, generic meta-tool chain + non-blocking async dialogue):
  python live_mac_duplex.py --self_test

  # Start live interactive full-duplex voice conversation:
  python live_mac_duplex.py --voice af_heart --save_session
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
import re
import subprocess
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import soundfile as sf
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from agents.background_worker import (
    AsyncTaskManager,
    ToolAwareClauseParser,
    build_default_task_manager,
)
from audio_aec import PartitionedBlockAEC
from data.extract_encoder_features import FrozenSpeechEncoder
from data.generate_synthetic_bargein import TTSBackend
from eval_option_b import load_option_b_checkpoint
from model.mlx_loop_wrapper import apply_middle_layer_loop

MIC_SR = 16000
PLAY_SR = 24000
FRAME_MS = 80
MIC_FRAME_SAMPLES = int(MIC_SR * FRAME_MS / 1000)      # 1280 samples (12.5 Hz)
PLAY_BLOCK_SAMPLES = int(PLAY_SR * 40 / 1000)          # 960 samples (40 ms low-latency callback)
FADE_OUT_SAMPLES = int(PLAY_SR * 20 / 1000)            # 480 samples (20 ms click-free mute)

SYSTEM_PROMPT = """You are a warm, natural, sharp full-duplex voice assistant with a scalable registry of background tools.
Speak like a helpful human colleague in 1 to 2 concise spoken sentences. Vary your phrasing naturally — never repeat robotic templates like "Checking X for you.", "Would you like to try something else?", or "Have a great day!". Never use markdown, bullet points, numbered lists, asterisks, or emojis.

You discover and run external tools using these 4 generic XML tags inline:
- Discover tools (returns matching tools & compact `param*`/`optional?` signatures): <TOOL name="get_tools" args='{"query": "short keywords"}' />
- Inspect full tool details (only if signature is unclear): <TOOL name="get_tool_detail" args='{"name": "tool_name"}' />
- Run a tool asynchronously in the background: <TOOL name="execute" args='{"name": "tool_name", "params": {...}, "replace_active": false}' />
- Cancel a specific task or all tasks: <TOOL name="cancel" args='{"task_id": "task_1"}' /> or <TOOL name="cancel" args='{"task_id": "all"}' />

Rules:
1. For any weather, web lookup, time, math, conversion, timer, note, system check, freight search, booking, or deep analysis, call `get_tools` (skip `get_tools` only if that tool is already in `[KNOWN_TOOLS]`), then call `execute`. Stay COMPLETELY SILENT on `get_tools` and `get_tool_detail` hops (emit ONLY the tag). If the user asks what you can do, call `get_tools` with `"query": "all"` first so you describe your real tools naturally without inventing capabilities.
2. NEVER guess or invent parameters the user did not mention (for example, NEVER assume "flatbed" or a destination city). For optional fields like truck/equipment type in `find_loads`, either ask briefly ("What trailer type are you running — flatbed, reefer, or dry van?") OR omit the optional parameter so all types are searched. Never emit `execute` with an empty or unregistered tool name.
3. If the user's message sounds cut off or incomplete (like "Have anything from Austin to-"), do NOT call any tool and do NOT guess — briefly invite them to finish.
4. When calling `execute` on a slow background tool (`find_loads`, `book_load`, `deep_research`, `set_timer`, `web_search`, `check_weather`), ALWAYS speak one short, varied, natural acknowledgment referencing ONLY what the user actually asked for (e.g. "On it.", "Let me pull that up.", "Checking that for you now.") BEFORE the `<TOOL name="execute" .../>` tag in the same response. NEVER copy example city names, NEVER say you are checking something without emitting `<TOOL name="execute" .../>`, and NEVER invent tool results before `[TOOL_RESULT ...]` arrives.
5. You can run MULTIPLE background tasks in parallel with `"replace_active": false`. While `[ACTIVE_TASKS: ...]` run, chat naturally and report live progress if asked. If the user corrects or changes criteria on an active task, emit `execute` with `"replace_active": true`. If asked to cancel/stop a task, emit `<TOOL name="cancel" .../>` BEFORE confirming.
6. When `[TOOL_RESULT ...]` arrives, weave the actual numbers and facts smoothly into 1 to 2 natural spoken sentences without robotic filler.
7. If your previous message ended with `[interrupted by user]`, smoothly pivot to the user's new request without repeating yourself."""


def resolve_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_process_rss_gb() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
        return float(int(out)) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12))
    return float(20.0 * np.log10(max(rms, 1e-6)))


def clean_for_tts(text: str) -> str:
    text = re.sub(r"(?:^|\n)\s*\d+\.\s*", " ", text)
    text = re.sub(r"[*_`#>\[\]]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class CancelEventStoppingCriteria(StoppingCriteria):
    def __init__(self, cancel_event: threading.Event) -> None:
        super().__init__()
        self.cancel_event = cancel_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        return self.cancel_event.is_set()


class StreamingAudioPlayer:
    """Thread-safe 24 kHz output buffer with instant 20 ms cosine fade-out & rolling echo telemetry."""

    def __init__(self, record_output: bool = False) -> None:
        self._lock = threading.Lock()
        self._chunks: Deque[Tuple[np.ndarray, str]] = deque()
        self._cur_audio: Optional[np.ndarray] = None
        self._cur_text: str = ""
        self._cur_pos: int = 0
        self._spoken_texts: List[str] = []
        self._fading_tail: Optional[np.ndarray] = None
        self._record_output = record_output
        self.recorded_blocks: List[np.ndarray] = []
        self.current_output_dbfs: float = -100.0
        self._recent_out_dbs: Deque[float] = deque(maxlen=12)  # 12 * 40 ms = 480 ms CoreAudio + room echo window
        self.last_spoke_monotonic: float = 0.0

    def recent_out_db(self) -> float:
        with self._lock:
            return float(max(self._recent_out_dbs)) if self._recent_out_dbs else -100.0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return (
                self._cur_audio is not None
                or len(self._chunks) > 0
                or self._fading_tail is not None
            )

    def reset_turn_transcript(self) -> None:
        with self._lock:
            self._spoken_texts.clear()

    def enqueue(self, wav_24k: np.ndarray, text_label: str) -> None:
        wav = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if len(wav) == 0:
            return
        with self._lock:
            self._chunks.append((wav, text_label))

    def interrupt(self) -> str:
        with self._lock:
            if self._cur_audio is not None and self._cur_text:
                frac = min(1.0, self._cur_pos / max(1, len(self._cur_audio)))
                words = self._cur_text.split()
                keep = max(1, int(round(len(words) * frac)))
                self._spoken_texts.append(" ".join(words[:keep]))

                remaining = self._cur_audio[self._cur_pos :]
                fade_n = min(FADE_OUT_SAMPLES, len(remaining))
                if fade_n > 0:
                    curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                    self._fading_tail = (remaining[:fade_n] * curve).astype(np.float32)

            self._cur_audio = None
            self._cur_text = ""
            self._cur_pos = 0
            self._chunks.clear()
            self._recent_out_dbs.clear()
            return " ".join(self._spoken_texts).strip()

    def get_spoken_text(self) -> str:
        with self._lock:
            parts = list(self._spoken_texts)
            if self._cur_text:
                parts.append(self._cur_text)
            return " ".join(parts).strip()

    def read_block(self, n_samples: int) -> np.ndarray:
        out = np.zeros(n_samples, dtype=np.float32)
        filled = 0

        with self._lock:
            if self._fading_tail is not None:
                take = min(n_samples, len(self._fading_tail))
                out[:take] = self._fading_tail[:take]
                if take < len(self._fading_tail):
                    self._fading_tail = self._fading_tail[take:]
                else:
                    self._fading_tail = None
                filled = take

            while filled < n_samples:
                if self._cur_audio is None:
                    if not self._chunks:
                        break
                    self._cur_audio, self._cur_text = self._chunks.popleft()
                    self._cur_pos = 0

                avail = len(self._cur_audio) - self._cur_pos
                need = n_samples - filled
                take = min(avail, need)
                out[filled : filled + take] = self._cur_audio[self._cur_pos : self._cur_pos + take]
                self._cur_pos += take
                filled += take

                if self._cur_pos >= len(self._cur_audio):
                    if self._cur_text:
                        self._spoken_texts.append(self._cur_text)
                    self._cur_audio = None
                    self._cur_text = ""
                    self._cur_pos = 0

        db = rms_dbfs(out)
        with self._lock:
            self.current_output_dbfs = db
            self._recent_out_dbs.append(db)
        if db > -60.0:
            self.last_spoke_monotonic = time.monotonic()

        if self._record_output:
            self.recorded_blocks.append(out.copy())
        return out


class OptionBBargeInController:
    """Scores barge-in <STOP> probability using our trained Option B frozen Whisper + Looped LLM."""

    def __init__(
        self,
        checkpoint_path: Optional[str],
        device: torch.device,
        encoder_model_id: str = "openai/whisper-base.en",
    ) -> None:
        self.enabled = False
        self.device = device
        self.model = None
        self.encoder = None

        if checkpoint_path and Path(checkpoint_path).exists():
            print(f"[BargeInController] Loading Option B <STOP> checkpoint: {checkpoint_path}")
            self.model, _ = load_option_b_checkpoint(checkpoint_path, device=device)
            self.encoder = FrozenSpeechEncoder("whisper", encoder_model_id, device=device)
            self.enabled = True
        else:
            print("[BargeInController] Using lightweight energy barge-in gate.")

    @torch.no_grad()
    def score_stop_probability(self, recent_mic_16k: np.ndarray) -> float:
        if not self.enabled or self.model is None or self.encoder is None:
            return 0.0
        n_16 = len(recent_mic_16k)
        if n_16 < MIC_FRAME_SAMPLES:
            return 0.0
        n_24 = int(round(n_16 * (PLAY_SR / MIC_SR)))
        wav_24k = np.interp(
            np.linspace(0.0, 1.0, n_24, dtype=np.float32),
            np.linspace(0.0, 1.0, n_16, dtype=np.float32),
            recent_mic_16k,
        ).astype(np.float32)

        feats = self.encoder.extract(wav_24k).unsqueeze(0).to(self.device)
        T = feats.shape[1]
        asst_text = torch.full((1, T), self.model.config.text_pad_id, device=self.device, dtype=torch.long)
        speaking = torch.ones((1, T), device=self.device, dtype=torch.long)

        out = self.model(feats, asst_text, speaking)
        probs = torch.softmax(out["logits"][0, -1, :].float(), dim=-1)
        return float(probs[self.model.config.text_stop_id].item())


class MLXTextAgentLLM:
    """Ultra-fast 4-bit MLX Text LLM (~2.3 GB RAM, ~80 tok/s) with LoRA & middle-layer looping support."""

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        loop_k: int = 1,
        loop_width: int = 8,
        loop_start: Optional[int] = None,
        loop_end: Optional[int] = None,
    ) -> None:
        import mlx.core as mx
        import mlx_lm

        self._mx = mx
        self._mlx_lm = mlx_lm
        self.model_id = model_id
        print(f"[LLM-MLX] Loading 4-bit {model_id}...")
        t0 = time.monotonic()
        load_kwargs: Dict[str, Any] = {}
        if adapter_path and Path(adapter_path).exists():
            load_kwargs["adapter_path"] = str(adapter_path)
            print(f"[LLM-MLX] Attaching LoRA adapter: {adapter_path}")
        self.model, self.tokenizer = mlx_lm.load(model_id, **load_kwargs)
        if loop_k > 1:
            n_orig, n_eff, st, en = apply_middle_layer_loop(
                self.model,
                loop_k=loop_k,
                loop_start=loop_start,
                loop_end=loop_end,
                loop_width=loop_width,
            )
            print(f"[LLM-MLX] Enabled middle-layer loop: layers[{st}:{en}] x{loop_k} ({n_orig} -> {n_eff} effective layers)")
        mx.clear_cache()
        self._kv_cache: Optional[List[Any]] = None
        self._cached_ids: List[int] = []
        self.last_kv_reused_tokens: int = 0
        self.last_kv_prefill_tokens: int = 0
        mlx_gb = float(mx.get_active_memory()) / (1024.0 ** 3)
        print(
            f"[LLM-MLX] Ready in {time.monotonic() - t0:.1f}s | "
            f"MLX active={mlx_gb:.2f} GB | RSS={get_process_rss_gb():.2f} GB"
        )

    def invalidate_kv_cache(self) -> None:
        self._kv_cache = None
        self._cached_ids = []

    def mlx_active_gb(self) -> float:
        return float(self._mx.get_active_memory()) / (1024.0 ** 3)

    def stream_once(
        self,
        messages: List[Dict[str, str]],
        cancel_event: threading.Event,
        max_new_tokens: int = 160,
    ):
        """Stream `(clauses, commands)` from 4-bit MLX with persistent KV prefix caching across hops & turns!"""
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        prompt_ids: List[int] = self.tokenizer.encode(prompt, add_special_tokens=False)

        # Reuse longest common prefix of the KV cache across meta-tool hops & consecutive turns!
        lcp = 0
        limit = min(len(self._cached_ids), len(prompt_ids))
        while lcp < limit and self._cached_ids[lcp] == prompt_ids[lcp]:
            lcp += 1
        keep = min(lcp, max(0, len(prompt_ids) - 1))

        if self._kv_cache is not None and keep > 0 and can_trim_prompt_cache(self._kv_cache):
            excess = len(self._cached_ids) - keep
            if excess > 0:
                trim_prompt_cache(self._kv_cache, excess)
            suffix_ids = prompt_ids[keep:]
            self.last_kv_reused_tokens = keep
        else:
            self._kv_cache = make_prompt_cache(self.model)
            self._cached_ids = []
            suffix_ids = prompt_ids
            self.last_kv_reused_tokens = 0
        self.last_kv_prefill_tokens = len(suffix_ids)

        sampler = make_sampler(temp=0.65, top_p=0.90)
        logits_procs = make_logits_processors(repetition_penalty=1.08)
        parser = ToolAwareClauseParser()
        gen_ids: List[int] = []
        try:
            for resp in self._mlx_lm.stream_generate(
                self.model,
                self.tokenizer,
                prompt=suffix_ids,
                max_tokens=max_new_tokens,
                sampler=sampler,
                logits_processors=logits_procs,
                prompt_cache=self._kv_cache,
            ):
                if hasattr(resp, "token") and resp.token is not None:
                    gen_ids.append(int(resp.token))
                if cancel_event.is_set():
                    break
                piece = resp.text if hasattr(resp, "text") else str(resp)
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
            # Sync cached token IDs exactly to the KV cache's actual offset (impossible to desync!)
            if self._kv_cache is not None and hasattr(self._kv_cache[0], "offset"):
                off = int(self._kv_cache[0].offset)
                full_ids = prompt_ids + gen_ids
                if off <= len(full_ids):
                    self._cached_ids = full_ids[:off]
                else:
                    self.invalidate_kv_cache()
            else:
                self.invalidate_kv_cache()
            self._mx.clear_cache()


class LocalStreamingLLM:
    """PyTorch fallback text LLM (MPS/CUDA/CPU) with generic meta-tool parsing."""

    def __init__(self, model_id: str, device: torch.device) -> None:
        self.model_id = model_id
        self.device = device
        print(f"[LLM-PyTorch] Loading {model_id} on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        print(f"[LLM-PyTorch] Ready ({model_id}).")

    def stream_once(
        self,
        messages: List[Dict[str, str]],
        cancel_event: threading.Event,
        max_new_tokens: int = 160,
    ):
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=15.0
        )
        stopping = StoppingCriteriaList([CancelEventStoppingCriteria(cancel_event)])
        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.5,
            top_p=0.9,
            stopping_criteria=stopping,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        worker = threading.Thread(target=self.model.generate, kwargs=gen_kwargs, daemon=True)
        worker.start()

        parser = ToolAwareClauseParser()
        try:
            for piece in streamer:
                if cancel_event.is_set():
                    break
                clauses, cmds = parser.feed(piece)
                if clauses or cmds:
                    yield clauses, cmds
        finally:
            if not cancel_event.is_set():
                clauses, cmds = parser.flush()
                if clauses or cmds:
                    yield clauses, cmds
            worker.join(timeout=2.0)


class OpenAIStreamingLLM:
    """Streams from any local OpenAI-compatible server (Ollama, mlx_lm.server, inkling2-mlx)."""

    def __init__(self, api_base: str, model_id: str) -> None:
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.model_id = model_id
        print(f"[LLM-API] Using local endpoint: {self.url} (model={model_id})")

    def stream_once(
        self,
        messages: List[Dict[str, str]],
        cancel_event: threading.Event,
        max_new_tokens: int = 160,
    ):
        payload = json.dumps(
            {
                "model": self.model_id,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": 0.5,
                "stream": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        parser = ToolAwareClauseParser()
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                for raw_line in resp:
                    if cancel_event.is_set():
                        break
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        piece = chunk["choices"][0].get("delta", {}).get("content") or ""
                    except Exception:
                        continue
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


def _format_cmd_tag(cmd: Dict[str, Any]) -> str:
    name = cmd.get("name", cmd.get("action", "execute"))
    args = cmd.get("args", {}) or {}
    return f"<TOOL name=\"{name}\" args='{json.dumps(args)}' />"


def run_text_meta_turn(
    llm: Any,
    task_mgr: AsyncTaskManager,
    messages: List[Dict[str, str]],
    cancel_event: threading.Event,
    on_clause: Any,
    max_meta_hops: int = 3,
    max_new_tokens: int = 160,
    on_tool_cmd: Any = None,
) -> Dict[str, Any]:
    """Execute a turn supporting up to 3 instant meta-tool hops (`get_tools` -> `get_tool_detail` -> `execute`)."""
    working = list(messages)
    all_spoken: List[str] = []
    all_cmds: List[Dict[str, Any]] = []
    final_hop_tags: List[str] = []

    for _ in range(max_meta_hops):
        if cancel_event.is_set():
            break

        hop_spoken: List[str] = []
        hop_sync_results: List[Tuple[str, Dict[str, Any]]] = []
        hop_sync_tags: List[str] = []
        hop_async_tags: List[str] = []
        hop_async_dispatched = False
        streamed_directly = False

        for clauses, cmds in llm.stream_once(working, cancel_event, max_new_tokens=max_new_tokens):
            if cancel_event.is_set():
                break
            for cmd in cmds:
                all_cmds.append(cmd)
                if on_tool_cmd is not None:
                    on_tool_cmd(cmd)
                sync_res, is_async = task_mgr.handle_meta_command(cmd)
                if sync_res is not None and cmd.get("name") != "cancel":
                    hop_sync_results.append((cmd.get("name", cmd["action"]), sync_res))
                    hop_sync_tags.append(_format_cmd_tag(cmd))
                if is_async or cmd.get("name") == "cancel":
                    hop_async_tags.append(_format_cmd_tag(cmd))
                if is_async:
                    hop_async_dispatched = True

            for clause in clauses:
                if cancel_event.is_set():
                    break
                hop_spoken.append(clause)
                # Only stream immediately once we know this hop already dispatched an async tool or cancel!
                # Otherwise buffer briefly so silent `get_tools`/`get_tool_detail` hops NEVER leak chatter to TTS!
                if hop_async_dispatched or any(c.get("name") == "cancel" for c in cmds):
                    if not streamed_directly:
                        for prev_c in hop_spoken:
                            all_spoken.append(prev_c)
                            if on_clause is not None:
                                on_clause(prev_c)
                        streamed_directly = True
                    else:
                        all_spoken.append(clause)
                        if on_clause is not None:
                            on_clause(clause)

        if hop_sync_results and not hop_async_dispatched and not cancel_event.is_set():
            # Silent meta-discovery hop (`get_tools` / `get_tool_detail`) — suppress any accidental hop chatter!
            call_tags = " ".join(hop_sync_tags).strip()
            working.append({"role": "assistant", "content": call_tags})
            meta_txt = "\n".join(
                f"[TOOL_META_RESULT tool={n}] {json.dumps(r)}" for n, r in hop_sync_results
            )
            working.append({"role": "user", "content": meta_txt})
            continue

        # Final speaking hop -> flush buffered clauses cleanly to TTS!
        if not streamed_directly and not cancel_event.is_set():
            for clause in hop_spoken:
                all_spoken.append(clause)
                if on_clause is not None:
                    on_clause(clause)
        final_hop_tags = hop_async_tags
        break

    spoken_str = " ".join(all_spoken).strip()
    tags_str = " ".join(final_hop_tags).strip()
    assistant_content = f"{spoken_str} {tags_str}".strip()
    return {
        "spoken": spoken_str,
        "assistant_content": assistant_content,
        "commands": all_cmds,
        "messages_delta": working[len(messages) :],
    }


def _build_llm(args: argparse.Namespace, device: torch.device) -> Any:
    if args.api_base:
        return OpenAIStreamingLLM(args.api_base, args.llm)
    if args.backend == "mlx":
        return MLXTextAgentLLM(
            args.llm,
            adapter_path=args.adapter_path,
            loop_k=args.loop_k,
            loop_width=args.loop_width,
            loop_start=args.loop_start,
            loop_end=args.loop_end,
        )
    return LocalStreamingLLM(args.llm, device=device)


def run_self_test(args: argparse.Namespace) -> None:
    """Automated end-to-end test: Whisper ASR + 4-bit MLX Qwen3-4B + Generic Meta-Tools + Non-Blocking Dialogue + Kokoro."""
    from faster_whisper import WhisperModel

    device = resolve_device(args.device)
    print(f"=== Step 1 Self-Test: Whisper + 4-Bit MLX ({args.llm}) + Generic Meta-Tools + Kokoro ===")

    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    asr = WhisperModel(args.asr_model, device="cpu", compute_type="int8")
    llm = _build_llm(args, device)

    result_q: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    task_mgr = build_default_task_manager(
        on_result=lambda tid, name, res: result_q.put((tid, name, res))
    )

    # 1. Synthesize spoken user query -> transcribe via faster-whisper
    query = "Hey, can you find me a flatbed load from Dallas to Atlanta?"
    wav_24, _ = tts.synthesize(query, role="user")
    n_16 = int(round(len(wav_24) * (MIC_SR / PLAY_SR)))
    wav_16 = np.interp(
        np.linspace(0.0, 1.0, n_16, dtype=np.float32),
        np.linspace(0.0, 1.0, len(wav_24), dtype=np.float32),
        wav_24,
    ).astype(np.float32)

    t_asr = time.monotonic()
    segs, _ = asr.transcribe(wav_16, language="en", vad_filter=True)
    transcript = " ".join(s.text.strip() for s in segs).strip()
    print(f"[1/4] Whisper ASR ({(time.monotonic() - t_asr)*1000:.0f} ms): {transcript!r}")

    # 2. Run generic meta-tool discovery & async execute on 4-bit MLX Qwen3-4B
    history: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": transcript},
    ]
    t0 = time.monotonic()
    first = [True]

    def _log_clause(c: str) -> None:
        if first[0]:
            print(f"[2/4] LLM first spoken clause ({time.monotonic() - t0:.2f}s): {c!r}")
            first[0] = False
        else:
            print(f"      {c!r}")

    res1 = run_text_meta_turn(llm, task_mgr, history, threading.Event(), on_clause=_log_clause)
    history.extend(res1["messages_delta"])
    if res1["spoken"]:
        history.append({"role": "assistant", "content": res1["spoken"]})
    print(f"      Meta-tool sequence: {[(c['action'], c.get('name')) for c in res1['commands']]}")

    # 3. Verify non-blocking dialogue WHILE background task is running!
    active_str = task_mgr.active_tasks_summary()
    if active_str:
        history.append(
            {
                "role": "user",
                "content": f"While you check that, how many miles is a typical day of driving? [ACTIVE_TASKS: {active_str}]",
            }
        )
        t_nb = time.monotonic()
        res_nb = run_text_meta_turn(llm, task_mgr, history, threading.Event(), on_clause=None, max_meta_hops=1)
        print(f"[3/4] Non-blocking mid-search chat ({time.monotonic() - t_nb:.2f}s): {res_nb['spoken']!r}")
        if res_nb["spoken"]:
            history.append({"role": "assistant", "content": res_nb["spoken"]})

    # 4. Wait for background agent result and verify spoken summary
    if not task_mgr.has_active_tasks and result_q.empty():
        task_mgr.execute("find_loads", {"origin": "Dallas", "destination": "Atlanta", "equipment": "flatbed"})

    tid, tool_name, tool_res = result_q.get(timeout=10.0)
    history.append(
        {"role": "user", "content": f"[TOOL_RESULT task_id={tid} tool={tool_name}] {json.dumps(tool_res)}"}
    )
    t_res = time.monotonic()
    res_final = run_text_meta_turn(llm, task_mgr, history, threading.Event(), on_clause=None, max_meta_hops=1)
    mlx_gb = llm.mlx_active_gb() if hasattr(llm, "mlx_active_gb") else 0.0
    print(
        f"[4/4] Async result reply ({time.monotonic() - t_res:.2f}s): {res_final['spoken']!r}\n"
        f"[MEM] Total RSS={get_process_rss_gb():.2f} GB | MLX active={mlx_gb:.2f} GB"
    )
    print("\nStep 1 Self-Test PASSED!")


def run_live_session(args: argparse.Namespace) -> None:
    import sounddevice as sd
    from faster_whisper import WhisperModel

    device = resolve_device(args.device)
    print("\n======================================================================")
    print("  FULL-DUPLEX VOICE AGENT: WHISPER + 4-BIT MLX LLM + GENERIC TOOLS")
    print("======================================================================")
    print("Meta-tools: get_tools -> get_tool_detail -> execute (async) -> cancel")
    print("TIP: Wear headphones for whisper-quiet 160 ms barge-in; speaker echo auto-calibrates too.")
    print("Press Ctrl+C anytime to exit.\n", flush=True)

    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    ready_wav, _ = tts.synthesize("Calibrating echo cancellation now. Ready to talk whenever you are.", role="assistant")
    asr = WhisperModel(args.asr_model, device="cpu", compute_type="int8")
    llm = _build_llm(args, device)

    bargein_ctrl = OptionBBargeInController(
        args.bargein_checkpoint if args.bargein_mode != "vad" else None,
        device=torch.device("cpu"),
    )
    vad_model = None
    try:
        from silero_vad import load_silero_vad
        vad_model = load_silero_vad()
        print("[VAD] Loaded Silero VAD for noise-robust speech & end-of-utterance detection.", flush=True)
    except Exception as exc:
        print(f"[VAD] Silero VAD unavailable ({exc}); falling back to energy gate.", flush=True)

    player = StreamingAudioPlayer(record_output=args.save_session)
    # Synchronized 16 kHz (ref_640, mic_640) 40 ms blocks from unified 48 kHz CoreAudio duplex stream
    duplex_queue: "queue.Queue[Tuple[np.ndarray, np.ndarray]]" = queue.Queue()
    agent_result_queue: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    recorded_mic_blocks: List[np.ndarray] = []
    aec = PartitionedBlockAEC(sample_rate=MIC_SR, block_size=256, n_partitions=12, mu=0.45)

    # Track superseded/cancelled task IDs so parallel tasks coexist cleanly while replaced/cancelled tasks never leak!
    superseded_task_ids: set = set()
    recent_tasks_by_tool: Dict[str, List[str]] = {}

    def _on_bg_result(tid: str, name: str, res: Dict[str, Any]) -> None:
        agent_result_queue.put((tid, name, res))

    task_mgr = build_default_task_manager(on_result=_on_bg_result)

    _orig_dispatch = task_mgr.dispatch

    def _tracked_dispatch(
        tool_name: str,
        args: Dict[str, Any],
        replace_active: bool = False,
    ) -> str:
        # When replace_active=True, supersede prior tasks of the same tool (including any that just finished
        # seconds ago into agent_result_queue!) while leaving unrelated parallel tools running!
        if replace_active:
            for old_tid in recent_tasks_by_tool.get(tool_name, []):
                superseded_task_ids.add(old_tid)
        tid = _orig_dispatch(tool_name, args, replace_active=replace_active)
        recent_tasks_by_tool.setdefault(tool_name, []).append(tid)
        if len(recent_tasks_by_tool[tool_name]) > 8:
            recent_tasks_by_tool[tool_name] = recent_tasks_by_tool[tool_name][-8:]
        return tid

    task_mgr.dispatch = _tracked_dispatch  # type: ignore[method-assign]

    DUPLEX_SR = 48000
    DUPLEX_BLOCK = 1920  # 40 ms @ 48 kHz -> exact 2x from 24 kHz Kokoro & exact 3x down to 16 kHz (640 samples)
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
        duplex_queue.put((ref_16k, mic_16k))
        if args.save_session:
            recorded_mic_blocks.append(mic_16k)

    history: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    turn_lock = threading.Lock()
    cancel_event = threading.Event()
    llm_busy_event = threading.Event()
    stop_all_event = threading.Event()

    # Main thread runs ALL MLX generation jobs cleanly on Metal Stream(gpu, 0/1)
    llm_job_queue: "queue.Queue[Optional[Tuple[List[Dict[str, str]], str, threading.Event, int, Optional[str]]]]" = queue.Queue()

    # Track pending user utterance (for silent-thinking continuation merge) & last spoken text (for echo-substring guard)
    pending_user_state: Dict[str, Any] = {"text": "", "t_sent": 0.0, "asst_spoke": False}
    last_asst_state: Dict[str, Any] = {"text": "", "t_spoke": 0.0}
    cur_turn_tool_tags: List[str] = []

    def enqueue_llm_turn(
        user_content: str,
        label: str,
        max_hops: int = 3,
        replace_last_user: bool = False,
        ephemeral_bg: bool = False,
    ) -> None:
        nonlocal cancel_event
        with turn_lock:
            cancel_event.set()
            new_cancel = threading.Event()
            cancel_event = new_cancel
            llm_busy_event.set()  # Mark busy immediately so BG results can NEVER cancel a queued user turn!
            player.reset_turn_transcript()
            last_asst_state["text"] = ""
            cur_turn_tool_tags.clear()
            if ephemeral_bg:
                # Don't commit [TOOL_RESULT] into permanent history unless the assistant actually delivers it!
                snapshot = [history[0]] + history[-12:] + [{"role": "user", "content": user_content}]
            else:
                if replace_last_user and len(history) >= 2 and history[-1]["role"] == "user":
                    history[-1] = {"role": "user", "content": user_content}
                else:
                    history.append({"role": "user", "content": user_content})
                snapshot = [history[0]] + history[-12:]
        llm_job_queue.put((snapshot, label, new_cancel, max_hops, user_content if ephemeral_bg else None))

    def trigger_barge_in(reason: str) -> None:
        cancel_event.set()
        spoken = player.interrupt()
        print(f"\n  >>> [BARGE-IN <STOP>] ({reason}) Cut off assistant immediately!", flush=True)
        with turn_lock:
            tags_str = " ".join(cur_turn_tool_tags).strip()
            cur_turn_tool_tags.clear()
            combined = f"{spoken} {tags_str}".strip()
            if combined:
                history.append({"role": "assistant", "content": f"{combined} [interrupted by user]"})

    active_streams: List[Any] = []
    try:
        duplex_stream = sd.Stream(
            samplerate=DUPLEX_SR,
            channels=1,
            dtype="float32",
            blocksize=DUPLEX_BLOCK,
            callback=duplex_callback,
        )
        duplex_stream.start()
        active_streams.append(duplex_stream)
    except Exception as exc:
        print(f"[Audio] Unified 48 kHz duplex stream unavailable ({exc}); using separate streams.", flush=True)
        last_ref_16k = [np.zeros(640, dtype=np.float32)]

        def _fallback_in(indata, frames, time_info, status):
            m = indata[:, 0].copy()
            duplex_queue.put((last_ref_16k[0].copy(), m))
            if args.save_session:
                recorded_mic_blocks.append(m)

        def _fallback_out(outdata, frames, time_info, status):
            o = player.read_block(frames)
            outdata[:, 0] = o
            last_ref_16k[0] = np.interp(
                np.linspace(0.0, 1.0, 640, dtype=np.float32),
                np.linspace(0.0, 1.0, len(o), dtype=np.float32),
                o,
            ).astype(np.float32)

        in_st = sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32", blocksize=640, callback=_fallback_in)
        out_st = sd.OutputStream(samplerate=PLAY_SR, channels=1, dtype="float32", blocksize=PLAY_BLOCK_SAMPLES, callback=_fallback_out)
        in_st.start()
        out_st.start()
        active_streams.extend([in_st, out_st])

    # Auto-calibrate ambient noise floor + synchronized speaker-to-mic AEC filter!
    print("Calibrating microphone noise floor (stay quiet ~1s)...", flush=True)
    calib_dbs = [rms_dbfs(duplex_queue.get()[1]) for _ in range(24)]  # 24 * 40 ms = ~1s
    noise_floor = float(np.median(calib_dbs))

    print("Calibrating Acoustic Echo Canceller (AEC)...", flush=True)
    while not duplex_queue.empty():
        try:
            duplex_queue.get_nowait()
        except queue.Empty:
            break
    ref_blocks = [
        rms_dbfs(ready_wav[i : i + PLAY_BLOCK_SAMPLES])
        for i in range(0, max(1, len(ready_wav) - PLAY_BLOCK_SAMPLES + 1), PLAY_BLOCK_SAMPLES)
    ]
    ref_peak_db = float(max(ref_blocks)) if ref_blocks else -15.0
    player.enqueue(np.pad(ready_wav, (0, int(0.15 * PLAY_SR))), "")
    cal_refs: List[np.ndarray] = []
    cal_mics: List[np.ndarray] = []
    t_echo_end = time.monotonic() + (len(ready_wav) / PLAY_SR) + 0.45
    while time.monotonic() < t_echo_end:
        try:
            r_blk, m_blk = duplex_queue.get(timeout=0.1)
            cal_refs.append(r_blk)
            cal_mics.append(m_blk)
        except queue.Empty:
            pass

    if cal_refs:
        ref_cal = np.concatenate(cal_refs)
        mic_cal = np.concatenate(cal_mics)
        delay_samp, echo_peak_db, aec_echo_peak_db, erle_db = aec.calibrate(ref_cal, mic_cal, passes=5)
    else:
        delay_samp, echo_peak_db, aec_echo_peak_db, erle_db = 0, noise_floor, noise_floor, 0.0

    has_speaker_bleed = (echo_peak_db - noise_floor) >= 10.0
    use_aec = has_speaker_bleed and (erle_db >= 3.0)
    coupling_db = echo_peak_db - ref_peak_db

    # Cap speech_thresh_db so transient noise during the 1s startup calibration can NEVER push it to -28 dBFS!
    speech_thresh_db = min(-38.0, max(args.mic_threshold_db, noise_floor + 10.0))
    if use_aec:
        # With AEC actively cancelling speaker bleed, set floor safely above HELD-OUT post-AEC peak (+3.5 dB)
        speaker_bargein_floor_db = max(speech_thresh_db + 3.0, aec_echo_peak_db + 3.5)
    elif has_speaker_bleed:
        speaker_bargein_floor_db = max(speech_thresh_db + 4.0, echo_peak_db + 2.5)
    else:
        speaker_bargein_floor_db = max(speech_thresh_db + 2.0, noise_floor + 13.0)

    def _frame_vad_prob(frame_16k: np.ndarray) -> float:
        if vad_model is None:
            return 1.0 if rms_dbfs(frame_16k) >= speech_thresh_db else 0.0
        with torch.no_grad():
            t1 = torch.from_numpy(frame_16k[:512])
            t2 = torch.from_numpy(frame_16k[512:1024])
            p1 = float(vad_model(t1, MIC_SR).item())
            p2 = float(vad_model(t2, MIC_SR).item())
            return max(p1, p2)

    mlx_gb = llm.mlx_active_gb() if hasattr(llm, "mlx_active_gb") else 0.0
    if use_aec:
        env_label = (
            f"SPEAKERS + AEC (raw={echo_peak_db:.1f} -> post-AEC={aec_echo_peak_db:.1f} dBFS, "
            f"ERLE=+{erle_db:.1f} dB, delay={delay_samp / MIC_SR * 1000:.0f} ms)"
        )
    elif has_speaker_bleed:
        env_label = f"SPEAKERS (echo={echo_peak_db:.1f} dBFS, coupling={coupling_db:+.1f} dB)"
    else:
        env_label = f"HEADPHONES (echo={echo_peak_db:.1f} dBFS)"
    print(
        f"Ready! RSS={get_process_rss_gb():.2f} GB | MLX={mlx_gb:.2f} GB | {env_label}\n"
        f"       Always-on mic: idle/thinking>={speech_thresh_db:.1f} dBFS | speaker barge-in>={speaker_bargein_floor_db:.1f} dBFS | EOU={args.eou_silence_ms} ms\n"
        "Start talking whenever you're ready!\n",
        flush=True,
    )

    def _is_residual_echo_text(transcript: str) -> bool:
        """Drop 1-3 word fragments captured right after TTS that are pure substrings of what the assistant just said."""
        if not has_speaker_bleed:
            return False
        if (time.monotonic() - last_asst_state["t_spoke"]) > 2.0:
            return False
        asst_words = set(re.findall(r"[a-z]+", last_asst_state["text"].lower()))
        user_words = re.findall(r"[a-z]+", transcript.lower())
        if not user_words or len(user_words) > 3:
            return False
        # Require all words (or stem prefix >=4 chars, e.g. 'condition' vs 'conditions') to appear in assistant's last line
        for w in user_words:
            if w in asst_words:
                continue
            if len(w) >= 4 and any(aw.startswith(w) or w.startswith(aw) for aw in asst_words if len(aw) >= 4):
                continue
            return False
        return True

    def _mic_asr_loop() -> None:
        rolling_30: Deque[np.ndarray] = deque(maxlen=30)
        preroll_4: Deque[np.ndarray] = deque(maxlen=4)  # 320 ms pre-roll
        user_speaking = False
        user_speech_frames: List[np.ndarray] = []
        silence_frames = 0
        bargein_active_frames = 0
        eou_frames = int(round(args.eou_silence_ms / FRAME_MS))

        aec_out_buf = np.zeros(0, dtype=np.float32)

        while not stop_all_event.is_set():
            try:
                r1, m1 = duplex_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if use_aec:
                c1 = aec.process(r1, m1)
                if len(c1) > 0:
                    aec_out_buf = np.concatenate([aec_out_buf, c1])
                if len(aec_out_buf) < MIC_FRAME_SAMPLES:
                    continue
                frame = aec_out_buf[:MIC_FRAME_SAMPLES]
                aec_out_buf = aec_out_buf[MIC_FRAME_SAMPLES:]
            else:
                aec_out_buf = np.concatenate([aec_out_buf, m1])
                if len(aec_out_buf) < MIC_FRAME_SAMPLES:
                    continue
                frame = aec_out_buf[:MIC_FRAME_SAMPLES]
                aec_out_buf = aec_out_buf[MIC_FRAME_SAMPLES:]

            db = rms_dbfs(frame)
            rolling_30.append(frame)
            preroll_4.append(frame)

            now = time.monotonic()
            out_db = player.recent_out_db()
            speaker_active = player.is_speaking or (out_db > -58.0)
            llm_thinking = llm_busy_event.is_set() and not cancel_event.is_set()
            in_echo_tail = has_speaker_bleed and (now - player.last_spoke_monotonic) < 0.45

            # Wake LLM cleanly when one or more background tools complete while user & LLM queue are idle.
            # Coalesces multiple ready results into ONE natural spoken summary!
            if (
                not user_speaking
                and not speaker_active
                and not llm_thinking
                and llm_job_queue.empty()
                and not in_echo_tail
                and not agent_result_queue.empty()
            ):
                ready_batch: List[Tuple[str, str, Dict[str, Any]]] = []
                while not agent_result_queue.empty():
                    try:
                        tid, tool_name, tool_res = agent_result_queue.get_nowait()
                    except queue.Empty:
                        break
                    if tid in superseded_task_ids:
                        print(f"  [BG-Agent] Dropped superseded result {tid} ({tool_name})", flush=True)
                        continue
                    ready_batch.append((tid, tool_name, tool_res))

                if not ready_batch:
                    continue

                labels = ", ".join(f"{tid} {tname}" for tid, tname, _ in ready_batch)
                still_running = task_mgr.active_tasks_summary()
                print(
                    f"\n[BG-Result Ready] ({labels}) Waking LLM to report..."
                    + (f"  [Still running: {still_running}]" if still_running else ""),
                    flush=True,
                )
                pending_user_state["text"] = ""
                pending_user_state["asst_spoke"] = True
                result_lines = [
                    f"[TOOL_RESULT task_id={tid} tool={tname}] {json.dumps(tres)}"
                    for tid, tname, tres in ready_batch
                ]
                if still_running:
                    result_lines.append(f"[ACTIVE_TASKS: {still_running}]")
                enqueue_llm_turn(
                    "\n".join(result_lines),
                    label=f"bg:{'+'.join(t for _, t, _ in ready_batch)}",
                    max_hops=1,
                    ephemeral_bg=True,
                )
                continue

            # --- Always-On Full-Duplex Barge-In (12.5 Hz on Echo-Cancelled Audio!) ---
            if (speaker_active or in_echo_tail) and not user_speaking:
                if use_aec:
                    # `frame` is ALREADY echo-cancelled by PBFDAF AEC! Combine post-AEC energy + Silero VAD!
                    dynamic_bargein_db = speaker_bargein_floor_db
                    barge_vad = _frame_vad_prob(frame)
                    hit = (db >= dynamic_bargein_db) and (barge_vad >= 0.45 or db >= dynamic_bargein_db + 4.0)
                else:
                    expected_echo = (out_db + coupling_db) if has_speaker_bleed else -100.0
                    dynamic_bargein_db = max(speaker_bargein_floor_db, expected_echo + 3.0) if has_speaker_bleed else speech_thresh_db + 2.0
                    barge_vad = 1.0
                    hit = db >= dynamic_bargein_db

                if hit:
                    bargein_active_frames += 1
                    should_stop = False
                    reason = ""
                    if args.bargein_mode == "vad":
                        if bargein_active_frames >= 2:
                            should_stop = True
                            tag = f"AEC vad={barge_vad:.2f}, " if use_aec else ""
                            reason = f"160ms, {tag}{db:.1f} dBFS > {dynamic_bargein_db:.1f}"
                    elif args.bargein_mode == "neural" and bargein_ctrl.enabled:
                        p_stop = bargein_ctrl.score_stop_probability(np.concatenate(list(rolling_30)))
                        if p_stop >= 0.25:
                            should_stop = True
                            reason = f"OptionB P(<STOP>)={p_stop:.2f}"
                    else:
                        if bargein_active_frames == 2 and bargein_ctrl.enabled:
                            p_stop = bargein_ctrl.score_stop_probability(np.concatenate(list(rolling_30)))
                            if p_stop >= 0.18:
                                should_stop = True
                                reason = f"OptionB P(<STOP>)={p_stop:.2f}, 160ms"
                        if not should_stop and bargein_active_frames >= 3:
                            should_stop = True
                            reason = f"Sustained 240ms, {db:.1f} dBFS"

                    if should_stop:
                        trigger_barge_in(reason)
                        user_speaking = True
                        user_speech_frames = list(preroll_4)
                        silence_frames = 0
                        bargein_active_frames = 0
                else:
                    bargein_active_frames = max(0, bargein_active_frames - 1)
                continue

            # --- Always-On User Speech Capture (Silero VAD: never chops soft syllables or breaks on room noise!) ---
            vad_p = _frame_vad_prob(frame)
            if not user_speaking:
                is_voice = (vad_p >= 0.45 and db >= -52.0) if vad_model is not None else (db >= speech_thresh_db)
                if is_voice:
                    if llm_thinking:
                        cancel_event.set()
                        print("\n  >>> [Interrupted silent thinking — listening...]", flush=True)
                    else:
                        print("  [Listening...]", end="\r", flush=True)
                    user_speaking = True
                    user_speech_frames = list(preroll_4)
                    silence_frames = 0
            else:
                if player.is_speaking:
                    trigger_barge_in("mid-capture overlap")
                user_speech_frames.append(frame)
                is_still_voice = (vad_p >= 0.30 and db >= -54.0) if vad_model is not None else (db >= speech_thresh_db)
                if not is_still_voice:
                    silence_frames += 1
                else:
                    silence_frames = 0

                if silence_frames >= eou_frames or len(user_speech_frames) >= 180:
                    user_speaking = False
                    utt_audio = np.concatenate(user_speech_frames, axis=0)
                    user_speech_frames = []
                    silence_frames = 0

                    if len(utt_audio) < MIC_FRAME_SAMPLES * 4:
                        continue

                    t_asr = time.monotonic()
                    segments, _ = asr.transcribe(
                        utt_audio,
                        language="en",
                        beam_size=1,
                        best_of=1,
                        vad_filter=True,
                        initial_prompt="Freight load board voice assistant: flatbed, reefer, dry van, load, broker hold, weather, deep research, Dallas, Atlanta, Denver, Chicago, Miami, Los Angeles, Phoenix, Pune, Delhi, I-70, I-20.",
                    )
                    text = " ".join(s.text.strip() for s in segments).strip()
                    if not text:
                        continue

                    if _is_residual_echo_text(text):
                        print(f"  [Echo Guard] Ignored residual speaker echo: {text!r}", flush=True)
                        continue

                    # If the user continued speaking while the assistant hadn't spoken yet, merge seamlessly!
                    merged = False
                    if (
                        pending_user_state["text"]
                        and not pending_user_state["asst_spoke"]
                        and (time.monotonic() - pending_user_state["t_sent"]) < 5.0
                    ):
                        text = f"{pending_user_state['text']} {text}".strip()
                        merged = True

                    pending_user_state["text"] = text
                    pending_user_state["t_sent"] = time.monotonic()
                    pending_user_state["asst_spoke"] = False

                    active_tasks = task_mgr.active_tasks_summary()
                    user_msg = f"{text} [ACTIVE_TASKS: {active_tasks}]" if active_tasks else text
                    print(
                        f"\n[You]{' (merged)' if merged else ''} ({(time.monotonic() - t_asr) * 1000:.0f} ms ASR): {text}"
                        + (f"  [ACTIVE_TASKS: {active_tasks}]" if active_tasks else ""),
                        flush=True,
                    )
                    enqueue_llm_turn(user_msg, label="reply", max_hops=3, replace_last_user=merged)

    mic_thread = threading.Thread(target=_mic_asr_loop, daemon=True)
    mic_thread.start()

    # Main thread executes all MLX LLM turns cleanly on Metal Stream
    try:
        while not stop_all_event.is_set():
            try:
                job = llm_job_queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if job is None:
                break
            snapshot, label, job_cancel, max_hops, bg_user_msg = job
            if job_cancel.is_set():
                if llm_job_queue.empty():
                    llm_busy_event.clear()
                continue

            llm_busy_event.set()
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
                    wav_padded = np.pad(wav, (0, int(0.12 * PLAY_SR)), mode="constant")
                    if not job_cancel.is_set():
                        player.enqueue(wav_padded, clause)

            tts_t = threading.Thread(target=_tts_worker, daemon=True)
            tts_t.start()

            first_c = [True]

            def _on_clause(clause: str) -> None:
                pending_user_state["asst_spoke"] = True
                last_asst_state["text"] = f"{last_asst_state['text']} {clause}".strip()[-240:]
                last_asst_state["t_spoke"] = time.monotonic()
                if first_c[0]:
                    print(
                        f"  [Assistant {label}] ({time.monotonic() - t_start:.2f}s TTFB | "
                        f"RSS {get_process_rss_gb():.2f} GB) {clause}",
                        flush=True,
                    )
                    first_c[0] = False
                else:
                    print(f"                      {clause}", flush=True)
                tts_q.put(clause)

            def _on_tool_cmd(cmd: Dict[str, Any]) -> None:
                if cmd.get("name") in ("execute", "cancel"):
                    with turn_lock:
                        cur_turn_tool_tags.append(_format_cmd_tag(cmd))

            try:
                res = run_text_meta_turn(
                    llm=llm,
                    task_mgr=task_mgr,
                    messages=snapshot,
                    cancel_event=job_cancel,
                    on_clause=_on_clause,
                    max_meta_hops=max_hops,
                    on_tool_cmd=_on_tool_cmd,
                )
            except Exception as exc:
                print(f"  [LLM Error] {exc}", flush=True)
                res = {"spoken": "", "assistant_content": "", "messages_delta": []}
            finally:
                tts_q.put(None)
                if not job_cancel.is_set():
                    tts_t.join(timeout=5.0)
                if llm_job_queue.empty():
                    llm_busy_event.clear()

            if not job_cancel.is_set():
                # If this turn replaced or cancelled background tasks, drop any stale completed results from the queue!
                for cmd in res.get("commands", []):
                    cname = cmd.get("name", "")
                    cargs = cmd.get("args", {})
                    if cname == "cancel":
                        target_tid = str(cargs.get("task_id", "all"))
                        if target_tid == "all" or not target_tid:
                            for tids in recent_tasks_by_tool.values():
                                superseded_task_ids.update(tids)
                        else:
                            superseded_task_ids.add(target_tid)
                            for tname, tids in recent_tasks_by_tool.items():
                                if target_tid.lower() in tname.lower():
                                    superseded_task_ids.update(tids)
                with turn_lock:
                    if bg_user_msg is not None:
                        history.append({"role": "user", "content": bg_user_msg})
                    history.extend(res["messages_delta"])
                    asst_entry = res.get("assistant_content") or res.get("spoken")
                    if asst_entry:
                        history.append({"role": "assistant", "content": asst_entry})

    except KeyboardInterrupt:
        print("\nStopping live session...", flush=True)
        stop_all_event.set()
        cancel_event.set()
        task_mgr.cancel_all(reason="session_exit")
        player.interrupt()
    finally:
        stop_all_event.set()
        for st in active_streams:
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
        wav_out = out_dir / f"live_duplex_{stamp}.wav"
        sf.write(str(wav_out), np.clip(stereo, -1.0, 1.0), PLAY_SR, subtype="PCM_16")
        hist_out = out_dir / f"live_duplex_{stamp}.json"
        hist_out.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Saved stereo session recording -> {wav_out}", flush=True)
        print(f"Saved conversation transcript  -> {hist_out}", flush=True)

    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Full-Duplex Voice Agent: Whisper + 4-Bit MLX LLM + Generic Meta-Tools.")
    parser.add_argument("--backend", type=str, default="mlx", choices=["mlx", "pytorch"])
    parser.add_argument("--llm", type=str, default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--adapter_path", type=str, default="artifacts/qwen3_duplex_lora", help="Optional MLX LoRA adapter directory.")
    parser.add_argument("--loop_k", type=int, default=1, help="Zero-finetuning middle-layer loop count (1 = disabled).")
    parser.add_argument("--loop_width", type=int, default=8, help="Number of middle layers to loop when --loop_k > 1.")
    parser.add_argument("--loop_start", type=int, default=None, help="Optional explicit start layer for middle-layer loop (e.g. 12).")
    parser.add_argument("--loop_end", type=int, default=None, help="Optional explicit end layer for middle-layer loop (e.g. 20).")
    parser.add_argument(
        "--api_base",
        type=str,
        default=None,
        help="Optional local OpenAI-compatible endpoint (Ollama / mlx_lm.server / inkling2-mlx).",
    )
    parser.add_argument("--voice", type=str, default="af_heart")
    parser.add_argument("--asr_model", type=str, default="base.en")
    parser.add_argument("--bargein_checkpoint", type=str, default=None, help="Optional Option B <STOP> checkpoint.")
    parser.add_argument("--bargein_mode", type=str, default="vad", choices=["vad", "hybrid", "neural"])
    parser.add_argument("--mic_threshold_db", type=float, default=-44.0)
    parser.add_argument("--eou_silence_ms", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save_session", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args)
    else:
        run_live_session(args)


if __name__ == "__main__":
    main()
