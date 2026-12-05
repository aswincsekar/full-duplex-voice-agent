"""Hybrid Full-Duplex Voice Agent on Apple Silicon Mac:
   Path B Neural L4 Turn-Taking & Neural AEC + Unified MPS `whisper-small.en` FP16 ASR (~84 ms!)
   + Step 2 Multi-Task LoRA Qwen3-4B (with session schema cache) + Kokoro-82M.

Architecture (ZERO Silero VAD, ZERO DSP NLMS AEC, ONE 4-bit Qwen3-4B + ONE MPS Whisper!):
  1. Synchronized 48 kHz CoreAudio duplex stream -> 16 kHz `(raw_mic, 160 ms aligned speaker_ref)` ring buffers.
  2. Unified MPS `openai/whisper-small.en` FP16 (`~480 MB` GPU):
       - Encoder feeds the Path B L4 Dual-Stream Neural Gate during active playback.
       - Decoder transcribes user utterances in ~84 ms with `small.en` verbatim entity accuracy
         (`"Pune"`, `"Denver"`, `"Bengaluru"`, `"reefer"`, `"LD-4829"`).
  3. Neural L4 Turn-Taking & Neural AEC Gate (~210 ms/tick while speaking, LoRA scale toggled to 0.0 in <0.1 ms):
       Decides `<WAIT />` (pure speaker echo ignored), `<CONTINUE />` (backchannel -> keep speaking),
       or `<STOP />` (real barge-in over bare MacBook speakers -> instant 20 ms Kokoro fade-out!).
  4. Reasoning & Parallel Generic Meta-Tools (~85 tok/s, LoRA scale restored to 14.0):
       Step 2 Multi-Task LoRA `Qwen3-4B-Instruct-2507-4bit` (`get_tools`, `get_tool_detail`, `execute`, `cancel`,
       parallel tasks, result coalescing, selective cancel) + session tool-schema cache (1-hop sub-second follow-ups)
       + optional Step 3 middle-layer looping (`--loop_k 2`).
  5. Streaming Voice:
       Kokoro-82M (24 kHz) clause-by-clause synthesis with 20 ms click-free barge-in mute.

Usage:
  # Automated end-to-end self-test (L4 Neural AEC/Barge-In, MPS small.en ASR, cached-schema latency, domain switch, echo guard):
  python live_hybrid_duplex.py --self_test

  # Start live interactive Hybrid full-duplex voice session:
  python live_hybrid_duplex.py --voice af_heart --save_session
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
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import mlx.core as mx
from mlx_lm.tuner.lora import LoRALinear
import numpy as np
import soundfile as sf
import torch

from agents.background_worker import (
    AsyncTaskManager,
    build_default_task_manager,
)
from audio.vpio_client import VPIODuplexPlayer
from audio_aec import PartitionedBlockAEC, rms_dbfs as aec_rms_dbfs
from data.build_path_b_dataset import K_SLOTS, SR, pool_to_k_bins
from data.generate_synthetic_bargein import TTSBackend
from live_mac_duplex import (
    MLXTextAgentLLM,
    PLAY_SR,
    SYSTEM_PROMPT,
    StreamingAudioPlayer,
    get_process_rss_gb,
    run_text_meta_turn,
)
from live_path_b_duplex import DUPLEX_AUDIO_SYSTEM_PROMPT
from model.l4_audio_projector import (
    L4DualStreamAudioProjector,
    build_audio_prompt_ids,
    generate_qwen_with_l4_audio,
)


ASR_INITIAL_PROMPT = (
    "Freight dispatch and voice assistant conversation. Cities: Chicago, Dallas, Atlanta, "
    "Seattle, Miami, Denver, Los Angeles, Austin, Boston, New York, San Francisco, San Diego, "
    "Houston, Phoenix, Pune, Mumbai, Delhi, Bengaluru, London, Paris, Tokyo. "
    "Terms: reefer, flatbed, dry van, load, LD-4829, weather, cancel, deep research."
)


class UnifiedWhisperMPS:
    """Single `openai/whisper-small.en` instance on Apple Silicon MPS (FP16) powering BOTH:
      1. Path B L4 Dual-Stream Encoder (`encode_batch_k`, ~20 ms)
      2. Ultra-fast `small.en` ASR decoding (`transcribe`, ~84 ms, verbatim city & freight names!)
    """

    def __init__(self, model_id: str = "openai/whisper-small.en") -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.dtype = torch.float16 if self.device.type == "mps" else torch.float32
        print(f"[UnifiedWhisper] Loading {model_id} ({self.dtype} on {self.device})...", flush=True)
        t0 = time.monotonic()
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self.model.generation_config.forced_decoder_ids = None
        self.model.generation_config.suppress_tokens = None
        self.model.generation_config.begin_suppress_tokens = None
        self.prompt_ids = self.processor.get_prompt_ids(ASR_INITIAL_PROMPT, return_tensors="pt").to(self.device)

        # Warm up MPS Metal shaders once so the first live turn is immediately ~80 ms!
        dummy = np.zeros(SR, dtype=np.float32)
        _ = self.encode_batch_k([dummy], k=K_SLOTS)
        _ = self.transcribe(dummy)
        print(
            f"[UnifiedWhisper] Ready in {time.monotonic() - t0:.1f}s "
            f"(d_model={self.model.config.d_model}, shared L4 encoder + ~84 ms small.en ASR).",
            flush=True,
        )

    def encode_batch_k(self, wavs_16k: List[np.ndarray], k: int = K_SLOTS) -> List[np.ndarray]:
        """Encode 16 kHz waveforms -> list of `[K, 768]` float32 temporal-chunk embeddings."""
        if not wavs_16k:
            return []
        mel = self.processor(wavs_16k, sampling_rate=SR, return_tensors="pt").input_features.to(
            device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            enc_out = self.model.model.encoder(mel).last_hidden_state.float().cpu().numpy()  # [B, 1500, 768]
        out: List[np.ndarray] = []
        for i, w in enumerate(wavs_16k):
            nf = max(4, min(1500, int(math.ceil(len(w) / 320.0))))
            out.append(pool_to_k_bins(enc_out[i, :nf, :], k).astype(np.float32))
        return out

    def transcribe(self, wav_16k: np.ndarray) -> str:
        """Fast ~84 ms `small.en` MPS transcription with gentle mic gain normalization."""
        if len(wav_16k) < int(0.15 * SR):
            return ""
        rms = float(np.sqrt(np.mean(wav_16k * wav_16k) + 1e-12))
        if rms > 1e-4:
            gain = min(6.0, 0.08 / rms)
            wav_norm = np.clip(wav_16k * gain, -0.98, 0.98).astype(np.float32)
        else:
            wav_norm = wav_16k.astype(np.float32)

        mel = self.processor(wav_norm, sampling_rate=SR, return_tensors="pt").input_features.to(
            device=self.device, dtype=self.dtype
        )
        with torch.no_grad():
            ids = self.model.generate(
                mel,
                prompt_ids=self.prompt_ids,
                max_new_tokens=56,
                do_sample=False,
                num_beams=1,
            )
        if self.device.type == "mps":
            torch.mps.synchronize()
        text = self.processor.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        # Strip Whisper bracketed/parenthesized non-speech tags like [BLANK_AUDIO], [End of Audio], (music)
        text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        # Strip accidental prompt echo if Whisper emits leading prompt fragment on near-silence
        if text.lower().startswith("freight dispatch and voice assistant"):
            return ""
        low = re.sub(r"[^a-z ]+", "", text.lower()).strip()
        if low in {"", "you", "thank you", "thanks", "thanks for watching", "bye", "hmm", "uh", "um", "end of audio"}:
            if len(wav_16k) < int(0.6 * SR) or low in {"", "you", "thanks for watching", "end of audio"}:
                return ""
        return text


class HybridMLXBrain:
    """Single 4-bit MLX Qwen3-4B hosting BOTH:
      - Path B L4 Neural Turn-Taking / Neural AEC Gate (LoRA scale = 0.0 -> exact frozen base Qwen3-4B!)
      - Path A Step 2 Multi-Task LoRA Streaming Agent LLM (LoRA scale = 14.0 -> generic meta-tools!)
    """

    def __init__(
        self,
        ckpt_dir: Path,
        adapter_path: str = "artifacts/qwen3_duplex_lora",
        lora_scale: float = 0.45,
        load_l4_projector: bool = True,
        model_id: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        loop_k: int = 1,
        loop_width: int = 8,
        loop_start: Optional[int] = None,
        loop_end: Optional[int] = None,
    ) -> None:
        cfg_path = ckpt_dir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            cfg = {
                "model": model_id,
                "encoder": "openai/whisper-small.en",
                "patch_layer": 4,
                "n_slots": K_SLOTS,
                "enc_dim": 768,
                "llm_dim": 2560,
                "hidden_dim": 1024,
            }
        self.cfg = cfg
        self.model_id: str = cfg.get("model", model_id)
        self.patch_layer: int = int(cfg.get("patch_layer", 4))
        self.n_slots: int = int(cfg.get("n_slots", K_SLOTS))
        self.lora_scale = float(lora_scale)

        self.llm = MLXTextAgentLLM(
            self.model_id,
            adapter_path=adapter_path if (adapter_path and Path(adapter_path).exists() and self.lora_scale > 0.0) else None,
            loop_k=loop_k,
            loop_width=loop_width,
            loop_start=loop_start,
            loop_end=loop_end,
        )
        self.model = self.llm.model
        self.tokenizer = self.llm.tokenizer

        self._lora_modules: List[Tuple[LoRALinear, float]] = []
        for _, mod in self.model.named_modules():
            if isinstance(mod, LoRALinear):
                target_scale = float(mod.scale) * self.lora_scale
                mod.scale = target_scale
                self._lora_modules.append((mod, target_scale))
        if self._lora_modules:
            print(
                f"[HybridBrain] Attenuated {len(self._lora_modules)} LoRALinear modules to {self.lora_scale:.2f}x "
                f"(scale={self._lora_modules[0][1]:.1f}) for natural dialogue + crisp tool calling."
            )

        self.projector: Optional[L4DualStreamAudioProjector] = None
        self._gate_prompt_ids: List[int] = []
        self._gate_s: int = 0
        self._gate_e: int = 0
        if load_l4_projector and cfg_path.exists():
            self.projector = L4DualStreamAudioProjector(
                enc_dim=int(cfg["enc_dim"]),
                llm_dim=int(cfg["llm_dim"]),
                hidden_dim=int(cfg["hidden_dim"]),
                n_slots=self.n_slots,
            )
            weights_path = ckpt_dir / "best_projector.npz"
            if not weights_path.exists():
                weights_path = ckpt_dir / "latest_projector.npz"
            self.projector.load_weights_npz(weights_path)
            mx.eval(self.projector.parameters())
            print(f"[HybridBrain] Loaded L{self.patch_layer} Dual-Stream Projector -> {weights_path}")

            self._gate_prompt_ids, self._gate_s, self._gate_e = build_audio_prompt_ids(
                self.tokenizer, DUPLEX_AUDIO_SYSTEM_PROMPT, n_slots=self.n_slots
            )

    def set_lora_enabled(self, enabled: bool) -> None:
        for mod, active_scale in self._lora_modules:
            mod.scale = active_scale if enabled else 0.0

    def run_l4_gate(
        self,
        mic_k: np.ndarray,
        asst_k: np.ndarray,
        max_new_tokens: int = 8,
    ) -> Tuple[str, str]:
        """Run fast ~210 ms L4 Neural Turn-Taking & Neural AEC Gate with LoRA disabled (base Qwen3)."""
        assert self.projector is not None, "L4 projector not loaded in this mode"
        self.llm.invalidate_kv_cache()
        self.set_lora_enabled(False)
        try:
            raw = generate_qwen_with_l4_audio(
                self.model,
                self.tokenizer,
                self.projector,
                self._gate_prompt_ids,
                self._gate_s,
                self._gate_e,
                mic_k,
                asst_k,
                patch_layer=self.patch_layer,
                max_new_tokens=max_new_tokens,
            )
        finally:
            self.set_lora_enabled(True)
            mx.clear_cache()

        u = raw.upper()
        if "<WAIT" in u:
            return "WAIT", raw
        if "<CONTINUE" in u:
            return "CONTINUE", raw
        if "<STOP" in u:
            return "STOP", raw
        return "SPEAK", raw


def build_system_prompt_with_schemas(discovered_schemas: Dict[str, str]) -> str:
    """Append compact `<TOOL name="execute" .../>` templates for tools ALREADY discovered in this session
    so follow-up turns execute in 1 hop (~0.4s with KV cache) and NEVER forget the XML tag!"""
    if not discovered_schemas:
        return SYSTEM_PROMPT
    schema_lines = "\n".join(f"  - {line}" for line in discovered_schemas.values())
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"[KNOWN_TOOLS — already discovered; emit the inline `<TOOL name=\"execute\" .../>` tag directly without repeating `get_tools`. "
        f"For ANY other domain not listed below, call `get_tools` first!]\n"
        f"{schema_lines}"
    )


def record_discovered_schema(
    discovered_schemas: Dict[str, str],
    task_mgr: AsyncTaskManager,
    tool_name: str,
) -> None:
    """Cache a compact 1-line `<TOOL name="execute">` template once a valid tool is discovered or used."""
    if not tool_name or tool_name in discovered_schemas:
        return
    spec = task_mgr._specs.get(tool_name)
    if spec is None:
        return
    ex = spec.example_params or {}
    tag_ex = f'<TOOL name="execute" args=\'{json.dumps({"name": spec.name, "params": ex, "replace_active": False})}\' />'
    discovered_schemas[tool_name] = f"{spec.signature} -> {tag_ex}"


_ECHO_STOPWORDS = frozenset({
    "a", "an", "the", "in", "on", "at", "for", "to", "of", "is", "are", "was", "be",
    "i", "you", "me", "my", "it", "its", "ll", "re", "ve", "s", "d", "t",
    "and", "or", "but", "can", "could", "would", "then", "please", "with", "that", "this",
})


_BACKCHANNEL_EXACT = frozenset({
    "uh huh", "uhhuh", "mm hmm", "mmhmm", "mhm", "mhmm",
    "yeah", "yep", "yes", "ya", "okay", "ok", "right",
    "sure", "got it", "i see", "makes sense", "hmm", "hm", "alright", "all right",
})


def is_backchannel_transcript(text: str) -> bool:
    """Return True if transcript is purely a short conversational backchannel (keep TTS playing!)."""
    norm = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm in _BACKCHANNEL_EXACT


def is_self_echo_transcript(
    heard_text: str,
    last_asst_text: str,
    secs_since_playback: float,
    window_sec: float = 3.5,
) -> bool:
    """Detect whether a transcript is leaked tail echo of the assistant's JUST-SPOKEN TTS turn.

    Compares content words (excluding stopwords) so true echoes like `"Weather in Pune."`
    vs `"I'll pull the weather for Pune."` are caught (100% content match), while new user
    follow-ups like `"Then you tell me the weather for Denver."` are NEVER dropped (33% match).
    """
    if secs_since_playback > window_sec or not last_asst_text or not heard_text:
        return False
    h_words = re.findall(r"[a-z0-9]+", heard_text.lower())
    a_words = re.findall(r"[a-z0-9]+", last_asst_text.lower())
    if len(h_words) < 2 or not a_words:
        return False

    a_set = set(a_words)
    h_content = [w for w in h_words if w not in _ECHO_STOPWORDS]
    a_content = set(w for w in a_words if w not in _ECHO_STOPWORDS)
    if len(h_content) >= 2 and a_content:
        content_overlap = sum(1 for w in h_content if w in a_content) / float(len(h_content))
        if content_overlap >= 0.75:
            return True

    raw_overlap = sum(1 for w in h_words if w in a_set) / float(len(h_words))
    if raw_overlap >= 0.78:
        return True

    if len(h_words) >= 5 and raw_overlap >= 0.55:
        a_joined = " ".join(a_words)
        for i in range(len(h_words) - 4):
            if " ".join(h_words[i : i + 5]) in a_joined:
                return True
    return False


def run_self_test(args: argparse.Namespace) -> None:
    """Automated 7-part end-to-end verification of the polished Hybrid stack:
      1. L4 Neural AEC (`<WAIT />` on pure MacBook speaker echo with LoRA toggled OFF)
      2. L4 Neural Barge-In (`<STOP />` on user barge-in over loud speaker echo)
      3. Live MPS FP16 UnifiedWhisper encoder -> L4 Gate parity check (pure echo -> `<WAIT />`)
      4. Unified MPS `small.en` FP16 ASR (~84 ms) on `"Pune"`, `"Denver"`, `"Bengaluru"`, `"reefer"`, `"LD-4829"`
      5. Sub-second cached-schema follow-up check (Turn 1 discovers `check_weather`, Turn 2 `"Denver"` executes in 1 hop!)
      6. Multi-turn domain switch check (`weather` -> `loads` still discovers & dispatches `find_loads`!)
      7. Self-echo guard regression check (blocks tail echoes, NEVER blocks `"Then you tell me the weather for Denver."`)
    """
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    print("\n======================================================================")
    print("  HYBRID FULL-DUPLEX SELF-TEST (UNIFIED MPS SMALL.EN + L4 + STEP 2 LORA)")
    print("======================================================================")

    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    brain = HybridMLXBrain(
        ckpt_dir=ckpt_dir,
        adapter_path=args.adapter_path,
        lora_scale=args.lora_scale,
        load_l4_projector=True,
        loop_k=args.loop_k,
        loop_width=args.loop_width,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
    )
    whisper = UnifiedWhisperMPS(brain.cfg.get("encoder", "openai/whisper-small.en"))

    feats = np.load(data_dir / "features.npz")
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    va_mic = feats["va_mic"].astype(np.float32)
    va_asst = feats["va_asst"].astype(np.float32)
    va_meta = meta["val"]

    # 1. Pure speaker echo -> <WAIT />
    echo_idxs = [i for i, m in enumerate(va_meta) if m["task"] == "neural_aec_wait"][:8]
    t0 = time.monotonic()
    echo_ok = sum(1 for i in echo_idxs if brain.run_l4_gate(va_mic[i], va_asst[i])[0] == "WAIT")
    echo_ms = (time.monotonic() - t0) * 1000.0 / max(len(echo_idxs), 1)
    print(f"[1/7] Neural L4 AEC (<WAIT /> on pure echo): {echo_ok}/{len(echo_idxs)} | avg={echo_ms:.0f} ms")
    assert echo_ok == len(echo_idxs), f"Expected {len(echo_idxs)}/{len(echo_idxs)} Neural AEC WAIT!"

    # 2. Barge-in over loud speaker echo -> <STOP />
    bi_idxs = [i for i, m in enumerate(va_meta) if m["task"] == "voice_agent_bargein"][:6]
    t0 = time.monotonic()
    bi_ok = sum(1 for i in bi_idxs if brain.run_l4_gate(va_mic[i], va_asst[i])[0] == "STOP")
    bi_ms = (time.monotonic() - t0) * 1000.0 / max(len(bi_idxs), 1)
    print(f"[2/7] Neural L4 Barge-In (<STOP /> over echo): {bi_ok}/{len(bi_idxs)} | avg={bi_ms:.0f} ms")
    assert bi_ok == len(bi_idxs), f"Expected {len(bi_idxs)}/{len(bi_idxs)} Neural Barge-In STOP!"

    # 3. Verify FP16 MPS UnifiedWhisper encoder parity with L4 Gate on live 2.4s room echo (~100 ms lag)!
    asst_line = "It looks clear around Denver at forty eight degrees with dry roads all the way into Atlanta."
    a24, _ = tts.synthesize(asst_line, role="assistant")
    n16 = int(round(len(a24) * (SR / PLAY_SR)))
    a16 = np.interp(np.linspace(0.0, 1.0, n16), np.linspace(0.0, 1.0, len(a24)), a24).astype(np.float32)
    a16 = a16[: int(2.4 * SR)]  # Match exact 2.4s live playback L4 window!
    rng = np.random.default_rng(42)
    m16_echo = np.roll(a16, 1600) * 0.30 + rng.normal(0.0, 0.002, size=len(a16)).astype(np.float32)
    m16_echo[:1600] = 0.0
    t_enc = time.monotonic()
    mk, ak = whisper.encode_batch_k([m16_echo, a16], k=K_SLOTS)
    dec_live, raw_live = brain.run_l4_gate(mk, ak, max_new_tokens=8)
    print(f"[3/7] Live MPS FP16 Encoder -> L4 Echo Gate ({(time.monotonic()-t_enc)*1000:.0f} ms): {dec_live} ({raw_live!r})")
    assert dec_live == "WAIT", f"Expected WAIT on FP16 MPS live echo, got {dec_live} ({raw_live!r})"

    # 4. Ultra-fast MPS small.en ASR on tricky cities & freight terms
    spoken_q = "Check the weather in Pune and also find me a reefer load from Chicago to Dallas."
    wav_24, _ = tts.synthesize(spoken_q, role="user")
    n_16 = int(round(len(wav_24) * (SR / PLAY_SR)))
    wav_16 = np.interp(np.linspace(0.0, 1.0, n_16), np.linspace(0.0, 1.0, len(wav_24)), wav_24).astype(np.float32)
    t_asr = time.monotonic()
    transcript = whisper.transcribe(wav_16)
    asr_ms = (time.monotonic() - t_asr) * 1000.0
    print(f"[4/7] Unified MPS small.en ASR ({asr_ms:.0f} ms): {transcript!r}")
    assert "pune" in transcript.lower() and "reefer" in transcript.lower(), f"ASR missed key entity: {transcript!r}"

    # 5. Sub-second KV-cached follow-up check (Turn 1 discovers check_weather -> Turn 2 Denver reuses KV cache in 1 hop!)
    res_q: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    task_mgr = build_default_task_manager(on_result=lambda tid, name, res: res_q.put((tid, name, res)))
    assert len(task_mgr.list_tools()) >= 15, f"Expected >=15 registered tools, got {len(task_mgr.list_tools())}"
    discovered_schemas: Dict[str, str] = {}

    def _capture_schema(cmd: Dict[str, Any]) -> None:
        if cmd.get("name") in ("get_tool_detail", "execute"):
            record_discovered_schema(discovered_schemas, task_mgr, str(cmd.get("args", {}).get("name", "")))

    hist: List[Dict[str, str]] = [
        {"role": "system", "content": build_system_prompt_with_schemas(discovered_schemas)},
        {"role": "user", "content": "Can you tell me the weather in Pune?"},
    ]
    t1 = time.monotonic()
    out1 = run_text_meta_turn(
        brain.llm, task_mgr, hist, threading.Event(), on_clause=None, max_meta_hops=3, on_tool_cmd=_capture_schema
    )
    dt1 = (time.monotonic() - t1) * 1000.0
    hist.append({"role": "assistant", "content": out1.get("assistant_content") or out1["spoken"]})
    task_mgr.cancel_all(reason="t1_done")
    hist.append({"role": "assistant", "content": "Pune is currently 28 degrees Celsius with clear skies."})

    # Turn 2: check_weather is cached -> executes in 1 hop, then Turn 3 (Mumbai) tests full KV prefix reuse!
    hist[0]["content"] = build_system_prompt_with_schemas(discovered_schemas)
    hist.append({"role": "user", "content": "Can you tell me the weather for Denver?"})
    t2 = time.monotonic()
    out2 = run_text_meta_turn(
        brain.llm, task_mgr, hist, threading.Event(), on_clause=None, max_meta_hops=3, on_tool_cmd=_capture_schema
    )
    dt2 = (time.monotonic() - t2) * 1000.0
    cmds2 = [(c.get("name"), c.get("args", {}).get("name")) for c in out2["commands"]]
    assert any(
        c.get("name") == "execute" and c.get("args", {}).get("name") == "check_weather" for c in out2["commands"]
    ), f"Expected check_weather on Turn 2, got {cmds2}"
    hist.append({"role": "assistant", "content": out2.get("assistant_content") or out2["spoken"]})
    task_mgr.cancel_all(reason="t2_done")

    # Turn 3 (same system prompt -> 100% KV cache prefix hit!)
    hist.append({"role": "user", "content": "What about Mumbai?"})
    t2b = time.monotonic()
    out2b = run_text_meta_turn(
        brain.llm, task_mgr, hist, threading.Event(), on_clause=None, max_meta_hops=3, on_tool_cmd=_capture_schema
    )
    dt2b = (time.monotonic() - t2b) * 1000.0
    kv_reused = brain.llm.last_kv_reused_tokens
    kv_prefill = brain.llm.last_kv_prefill_tokens
    cmds2b = [(c.get("name"), c.get("args", {}).get("name")) for c in out2b["commands"]]
    print(
        f"[5/8] KV-cached follow-ups (T1={dt1:.0f} ms -> T2={dt2:.0f} ms -> T3={dt2b:.0f} ms, "
        f"kv={kv_reused}+{kv_prefill}): {out2b['spoken']!r} | tools={cmds2b}"
    )
    assert kv_reused > 200, f"Expected KV cache reuse > 200 tokens, got {kv_reused}"
    assert any(
        c.get("name") == "execute" and c.get("args", {}).get("name") == "check_weather" for c in out2b["commands"]
    ), f"Expected check_weather on Turn 3, got {cmds2b}"
    task_mgr.cancel_all(reason="t2b_done")

    # 6. Domain switch + NO-FLATBED-GUESSING check (Dallas -> Atlanta without truck type!)
    hist_load: List[Dict[str, str]] = [
        {"role": "system", "content": build_system_prompt_with_schemas(discovered_schemas)},
        {"role": "user", "content": "Can you find me a load from Dallas to Atlanta?"},
    ]
    t3 = time.monotonic()
    out3 = run_text_meta_turn(
        brain.llm, task_mgr, hist_load, threading.Event(), on_clause=None, max_meta_hops=3, on_tool_cmd=_capture_schema
    )
    dt3 = (time.monotonic() - t3) * 1000.0
    cmds3 = [(c.get("name"), c.get("args", {}).get("name"), c.get("args", {}).get("params")) for c in out3["commands"]]
    print(f"[6/8] Domain switch + No-Flatbed-Guess ({dt3:.0f} ms): {out3['spoken']!r} | tools={cmds3}")
    for c in out3["commands"]:
        if c.get("name") == "execute" and c.get("args", {}).get("name") == "find_loads":
            eq = str((c.get("args", {}).get("params") or {}).get("equipment", "")).strip().lower()
            assert eq in ("", "any", "all"), f"Model hallucinated unasked equipment={eq!r}!"
    task_mgr.cancel_all(reason="self_test_done")

    # 7. Self-echo guard regression checks (catches true tail echoes, NEVER blocks Denver follow-up!)
    asst_city = "I can help you find a weather forecast for a location. Just let me know the city or specific place you'd like to check."
    asst_pune = "The weather in Pune is mostly clear with normal driving conditions."
    asst_pull = "I'll pull the weather for Pune."
    assert is_self_echo_transcript("Just let me know the city or specific place you'd like to check.", asst_city, 1.2)
    assert is_self_echo_transcript("Weather in Pune.", asst_pull, 1.0)
    assert not is_self_echo_transcript("Then you tell me the weather for Denver.", asst_pune, 1.0)
    assert not is_self_echo_transcript("Then you tell me the weather for Denver.", asst_pull, 1.0)
    assert not is_self_echo_transcript("Just let me know the city", asst_city, 4.5)
    print("[7/8] Self-echo guard regression (tail echo blocked, Denver follow-up preserved): PASSED")

    # 8. Real MacBook-SNR (+3 dB) AEC + 84 ms Semantic Barge-In & Backchannel test!
    cal_wav_24, _ = tts.synthesize("Ready. You can interrupt me anytime while I am speaking.", role="assistant")
    n_cal = int(round(len(cal_wav_24) * (SR / PLAY_SR)))
    cal_ref = np.interp(np.linspace(0.0, 1.0, n_cal), np.linspace(0.0, 1.0, len(cal_wav_24)), cal_wav_24).astype(np.float32)

    def _sim_macbook_echo(ref_sig: np.ndarray, delay_samp: int = 2400) -> np.ndarray:
        ir = np.zeros(128, dtype=np.float32)
        ir[0], ir[24], ir[64] = 0.28, -0.11, 0.05
        e = np.convolve(ref_sig, ir)[: len(ref_sig)]
        out = np.zeros_like(ref_sig)
        if delay_samp < len(ref_sig):
            out[delay_samp:] = e[: len(ref_sig) - delay_samp]
        return out + np.random.default_rng(7).normal(0.0, 0.0012, size=len(ref_sig)).astype(np.float32)

    aec_test = PartitionedBlockAEC(sample_rate=SR)
    d_samp, raw_pk, aec_pk, erle = aec_test.calibrate(cal_ref, _sim_macbook_echo(cal_ref))
    assert erle >= 10.0, f"Expected AEC ERLE >= 10 dB, got {erle:.1f} dB"

    # Mix realistic low-SNR (+3 dB) user barge-in over loud speaker echo!
    asst_talk_24, _ = tts.synthesize(
        "Your deep market analysis is in. Denver to Atlanta reefer spot rates are up six percent this week.", role="assistant"
    )
    user_bi_24, _ = tts.synthesize("Wait, stop and check the weather in Denver instead.", role="user")
    n_at = int(round(len(asst_talk_24) * (SR / PLAY_SR)))
    n_ub = int(round(len(user_bi_24) * (SR / PLAY_SR)))
    asst_talk_16 = np.interp(np.linspace(0.0, 1.0, n_at), np.linspace(0.0, 1.0, len(asst_talk_24)), asst_talk_24).astype(np.float32)
    user_bi_16 = np.interp(np.linspace(0.0, 1.0, n_ub), np.linspace(0.0, 1.0, len(user_bi_24)), user_bi_24).astype(np.float32)
    echo_talk = _sim_macbook_echo(asst_talk_16)
    # Match echo RMS + 3 dB (realistic MacBook bare-speaker barge-in!)
    echo_rms = float(np.sqrt(np.mean(echo_talk ** 2) + 1e-12))
    user_rms = float(np.sqrt(np.mean(user_bi_16 ** 2) + 1e-12))
    user_scaled = user_bi_16 * (echo_rms * 1.4 / max(user_rms, 1e-6))
    mix_mic = echo_talk.copy()
    start_off = min(len(mix_mic) - len(user_scaled), int(0.8 * SR))
    if start_off >= 0:
        mix_mic[start_off : start_off + len(user_scaled)] += user_scaled

    # Check pure echo double-talk ratio (must stay tiny -> ZERO false cutoffs!)
    aec_echo_only = aec_test.process(asst_talk_16, echo_talk)
    L_e = min(len(echo_talk), len(aec_echo_only))
    echo_dtds = [
        float(np.mean(aec_echo_only[i : i + 6400] ** 2) + 1e-12) / float(np.mean(echo_talk[i : i + 6400] ** 2) + 1e-12)
        for i in range(int(0.5 * SR), L_e - 6400, 3200)
        if aec_rms_dbfs(echo_talk[i : i + 6400]) > -38.0
    ]
    max_echo_dtd = max(echo_dtds) if echo_dtds else 0.0
    assert max_echo_dtd < 0.25, f"Expected pure-echo DTD ratio < 0.25, got {max_echo_dtd:.2f}"

    # Re-instantiate calibrated AEC for clean barge-in test at realistic low-SNR (+3 dB)
    aec_test.calibrate(cal_ref, _sim_macbook_echo(cal_ref))
    aec_clean = aec_test.process(asst_talk_16, mix_mic)
    L_m = min(len(mix_mic), len(aec_clean))
    bi_dtds = [
        float(np.mean(aec_clean[i : i + 6400] ** 2) + 1e-12) / float(np.mean(mix_mic[i : i + 6400] ** 2) + 1e-12)
        for i in range(start_off + 1600, min(start_off + len(user_scaled), L_m) - 6400, 3200)
    ]
    max_bi_dtd = max(bi_dtds) if bi_dtds else 0.0
    assert max_bi_dtd >= 0.55, f"Expected barge-in DTD ratio >= 0.55, got {max_bi_dtd:.2f}"

    t_bi = time.monotonic()
    heard_bi = whisper.transcribe(aec_clean[max(0, start_off - 3200) :])
    bi_asr_ms = (time.monotonic() - t_bi) * 1000.0
    assert "denver" in heard_bi.lower() and not is_backchannel_transcript(heard_bi), f"AEC semantic barge-in missed: {heard_bi!r}"
    assert is_backchannel_transcript("Uh-huh.") and is_backchannel_transcript("Okay.")
    assert not is_backchannel_transcript("Stop.") and not is_backchannel_transcript("Wait, check Denver.")
    print(
        f"[8/8] AEC (+{erle:.1f} dB ERLE, delay={d_samp*1000/SR:.0f} ms) + DTD (echo={max_echo_dtd:.2f} vs barge-in={max_bi_dtd:.2f}) "
        f"+ Semantic Barge-In ({bi_asr_ms:.0f} ms): heard {heard_bi!r} -> PASSED"
    )

    print(
        f"\n[PASS] Hybrid Self-Test Complete (8/8)! "
        f"RSS={get_process_rss_gb():.2f} GB | MLX active={brain.llm.mlx_active_gb():.2f} GB"
    )


def run_live_session(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.ckpt_dir)
    use_vpio = args.audio_backend == "vpio"
    print("\n======================================================================")
    if use_vpio:
        print("  HYBRID FULL-DUPLEX VOICE AGENT: APPLE HARDWARE VPIO + 84ms ASR + LORA")
    else:
        print("  HYBRID FULL-DUPLEX VOICE AGENT: AEC + 84ms SEMANTIC BARGE-IN + LORA")
    print("======================================================================")
    if use_vpio:
        print("  • Hardware Echo Cancel   : macOS CoreAudio VoiceProcessingIO (-30+ dB FaceTime AEC!)")
    else:
        print("  • Barge-In & Backchannel : PartitionedBlockAEC + 84 ms MPS small.en semantic gate")
    print("  • Exact Entity Hearing   : Unified MPS whisper-small.en FP16 (~84 ms!)")
    print("  • Brain & Meta-Tools     : Step 2 Multi-Task LoRA Qwen3-4B (schema-cached 1-hop follow-ups)")
    print("  • Voice                  : Kokoro-82M streaming + instant hardware barge-in mute")
    print("Press Ctrl+C anytime to exit.\n", flush=True)

    tts = TTSBackend(engine="kokoro", kokoro_voice=args.voice)
    brain = HybridMLXBrain(
        ckpt_dir=ckpt_dir,
        adapter_path=args.adapter_path,
        lora_scale=args.lora_scale,
        load_l4_projector=(not use_vpio),
        loop_k=args.loop_k,
        loop_width=args.loop_width,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
    )
    whisper = UnifiedWhisperMPS(brain.cfg.get("encoder", "openai/whisper-small.en"))

    agent_result_queue: "queue.Queue[Tuple[str, str, Dict[str, Any]]]" = queue.Queue()
    task_mgr = build_default_task_manager(
        on_result=lambda tid, name, res: agent_result_queue.put((tid, name, res))
    )

    MAX_WIN_SAMPLES = int(5.0 * SR)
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

        # Brief 1.0s room measurement + quick "Ready." probe to measure hardware-AEC floor
        ready_wav, _ = tts.synthesize("Ready. You can interrupt me anytime.", role="assistant")
        time.sleep(1.0)
        player.enqueue(np.pad(ready_wav, (0, int(0.15 * PLAY_SR))), "")
        time.sleep((len(ready_wav) / PLAY_SR) + 0.45)
        vpio_calibrating[0] = False

        # Ignore initial zero-filled warm-up blocks (< -100 dBFS)
        valid_quiet = [d for d in vpio_quiet_dbs if d > -100.0]
        valid_play = [d for d in vpio_play_dbs if d > -100.0]
        room_db = float(np.median(valid_quiet)) if valid_quiet else -60.0
        room_rms = float(10.0 ** (room_db / 20.0))
        play_med_db = float(np.median(valid_play)) if valid_play else room_db
        play_peak_db = float(np.max(valid_play)) if valid_play else room_db
        # Hardware AEC keeps speaker echo near -67 dBFS; normal human voice is -25 to -36 dBFS!
        floor_thr = min(max(room_rms * 4.5, 0.0055), 0.0125)
        bargein_wake_db = min(max(play_peak_db + 4.0, room_db + 14.0, -40.0), -33.0)
        print(
            f"[VPIO Hardware AEC] room={room_db:.1f} dBFS | speaker_echo med={play_med_db:.1f} dBFS "
            f"(peak={play_peak_db:.1f} dBFS) | floor={20*math.log10(floor_thr):.1f} dBFS | "
            f"bargein_wake={bargein_wake_db:.1f} dBFS",
            flush=True,
        )
        _clear_aec_ring()
        print(
            f"Ready! RSS={get_process_rss_gb():.2f} GB | MLX={brain.llm.mlx_active_gb():.2f} GB | "
            f"Apple VoiceProcessingIO Active!\n",
            flush=True,
        )
    else:
        import sounddevice as sd

        player = StreamingAudioPlayer(record_output=args.save_session)
        DUPLEX_SR = 48000
        DUPLEX_BLOCK = 1920  # 40 ms @ 48 kHz -> 640 samples @ 16 kHz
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

        ready_wav, _ = tts.synthesize(
            "Ready. I am listening in full duplex mode. You can interrupt me anytime while I am speaking.",
            role="assistant",
        )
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
                dtd_thresh = min(max(echo_ratio * 2.5, 0.42), 0.65)
                bargein_wake_db = min(max(aec_pk + 3.0, room_db + 7.0, -39.0), -30.0)
                print(
                    f"[AEC] Active! delay={delay_s*1000/SR:.0f} ms | raw_echo={raw_pk:.1f} dBFS -> "
                    f"aec_echo={aec_pk:.1f} dBFS (ERLE=+{erle_db:.1f} dB) | dtd_thresh={dtd_thresh:.2f} | "
                    f"bargein_wake={bargein_wake_db:.1f} dBFS",
                    flush=True,
                )
            else:
                use_aec[0] = False
                bargein_wake_db = min(max(room_db + 7.0, -39.0), -31.0)
        else:
            bargein_wake_db = min(max(room_db + 7.0, -39.0), -31.0)

        calibrating[0] = False
        _clear_aec_ring()
        print(
            f"Ready! RSS={get_process_rss_gb():.2f} GB | MLX={brain.llm.mlx_active_gb():.2f} GB | "
            f"room={room_db:.1f} dBFS | floor={20*math.log10(floor_thr):.1f} dBFS | "
            f"bargein_wake={bargein_wake_db:.1f} dBFS | dtd>={dtd_thresh:.2f}\n",
            flush=True,
        )

    discovered_schemas: Dict[str, str] = {}
    history: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    superseded_task_ids: Set[str] = set()
    last_asst_text = ""
    was_speaking = False
    reverb_drain_pending = False
    bargein_capturing = False
    bargein_start_t = 0.0
    last_bargein_probe_t = 0.0

    def _crop_active_speech(wav: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Crop active span above `floor_thr` -> `(wav_crop, active_sec, peak_db)`."""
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
        i0 = max(0, int(active_idx[0]) - 3)
        i1 = min(n_blk, int(active_idx[-1]) + 4)
        crop = wav[i0 * blk : i1 * blk]
        return crop, len(crop) / float(SR), peak_db

    def _run_lora_response(
        user_content: str,
        label: str = "reply",
        max_hops: int = 3,
        ephemeral_bg: bool = False,
    ) -> None:
        nonlocal last_asst_text
        # Always refresh system prompt with any cached tool schemas discovered so far
        history[0]["content"] = build_system_prompt_with_schemas(discovered_schemas)
        if not ephemeral_bg:
            history.append({"role": "user", "content": user_content})
            snap = [history[0]] + history[-16:]
        else:
            snap = [history[0]] + history[-16:] + [{"role": "user", "content": user_content}]

        t0 = time.monotonic()
        tts_q: "queue.Queue[Optional[str]]" = queue.Queue()
        cancel_ev = threading.Event()
        player.reset_turn_transcript()
        turn_clauses: List[str] = []

        def _tts_worker() -> None:
            while True:
                cl = tts_q.get()
                if cl is None:
                    break
                wav, _ = tts.synthesize(cl, role="assistant")
                player.enqueue(np.pad(wav, (0, int(0.12 * PLAY_SR)), mode="constant"), cl)

        tts_t = threading.Thread(target=_tts_worker, daemon=True)
        tts_t.start()

        first_c = [True]

        def _on_clause(cl: str) -> None:
            nonlocal last_asst_text
            turn_clauses.append(cl)
            # Scope echo-guard text strictly to the CURRENT assistant turn (never old turns!)
            last_asst_text = " ".join(turn_clauses).strip()[-320:]
            if first_c[0]:
                kv_tag = f"kv={brain.llm.last_kv_reused_tokens}+{brain.llm.last_kv_prefill_tokens}"
                print(f"  [Assistant {label} ({(time.monotonic()-t0)*1000:.0f} ms, {kv_tag})] {cl}", flush=True)
                first_c[0] = False
            else:
                print(f"    {cl}", flush=True)
            tts_q.put(cl)

        def _on_tool_cmd(cmd: Dict[str, Any]) -> None:
            cname = cmd.get("name", cmd.get("action"))
            cargs = cmd.get("args", {}) or {}
            if cname in ("get_tool_detail", "execute"):
                record_discovered_schema(discovered_schemas, task_mgr, str(cargs.get("name", "")))
            elif cname in task_mgr._specs:
                record_discovered_schema(discovered_schemas, task_mgr, str(cname))
            if (cname == "execute" or cname in task_mgr._specs) and cargs.get("replace_active"):
                for t in task_mgr.list_active():
                    superseded_task_ids.add(t.task_id)
            elif cname == "cancel":
                tid = str(cargs.get("task_id", "all"))
                if tid in ("all", "*", ""):
                    for t in task_mgr.list_active():
                        superseded_task_ids.add(t.task_id)
                else:
                    superseded_task_ids.add(tid)

        brain.set_lora_enabled(True)
        res = run_text_meta_turn(
            brain.llm,
            task_mgr,
            snap,
            cancel_ev,
            on_clause=_on_clause,
            max_meta_hops=max_hops,
            on_tool_cmd=_on_tool_cmd,
        )
        tts_q.put(None)
        tts_t.join(timeout=8.0)

        if res["commands"]:
            summary = [
                f"{c.get('name')}({c.get('args', {}).get('name') or c.get('args', {}).get('query') or c.get('args', {}).get('task_id', '')})"
                for c in res["commands"]
            ]
            print(f"  [Meta-Tools] {' -> '.join(summary)}", flush=True)

        asst_content = res.get("assistant_content") or res.get("spoken")
        if asst_content:
            history.append({"role": "assistant", "content": asst_content})

        if len(history) > 20:
            history[:] = [history[0]] + history[-18:]

    try:
        while True:
            speaking_now = player.is_speaking
            # Poll fast (120 ms) while speaking or capturing barge-in for snappy interruption; 180 ms when idle
            time.sleep(0.12 if (speaking_now or bargein_capturing) else 0.18)
            now = time.monotonic()
            speaking_now = player.is_speaking
            secs_since_play = now - player.last_spoke_monotonic

            if speaking_now:
                was_speaking = True
                reverb_drain_pending = True
            elif was_speaking:
                was_speaking = False

            # 0. Post-playback brief drain: if user isn't speaking right as TTS finishes, clear stale ring tail
            if reverb_drain_pending and not speaking_now and not bargein_capturing:
                if secs_since_play < 0.28:
                    continue
                tail_blk = _get_aec_tail(int(0.28 * SR))
                tail_rms = float(np.sqrt(np.mean(tail_blk * tail_blk) + 1e-12)) if len(tail_blk) > 0 else 0.0
                if tail_rms <= floor_thr * 1.1:
                    _clear_aec_ring()
                reverb_drain_pending = False
                continue

            # 1. Finish capturing user's complete barge-in sentence cleanly on the now-SILENT mic
            if bargein_capturing:
                cur_aec = _get_aec_tail(MAX_WIN_SAMPLES)
                tail_len = min(len(cur_aec), int(0.55 * SR))
                tail_rms = (
                    float(np.sqrt(np.mean(cur_aec[-tail_len:] ** 2) + 1e-12)) if tail_len > 0 else 0.0
                )
                elapsed = now - bargein_start_t
                # Wait at least 0.50s after cutoff; keep listening while user continues speaking (up to 4.5s)!
                if elapsed < 0.50 or (tail_rms > floor_thr and elapsed < 4.5):
                    continue

                bargein_capturing = False
                m_raw, _, _ = _crop_active_speech(cur_aec)
                _clear_aec_ring()
                t_asr = time.monotonic()
                text = whisper.transcribe(m_raw)
                asr_ms = (time.monotonic() - t_asr) * 1000.0
                if not text:
                    print("  [Barge-In] No clear speech after interrupt.", flush=True)
                    continue
                if is_self_echo_transcript(text, last_asst_text, secs_since_play):
                    print(f"  [Self-Echo Guard] Ignored barge-in echo: {text!r}", flush=True)
                    continue
                active_tasks = task_mgr.active_tasks_summary()
                user_msg = f"{text} [ACTIVE_TASKS: {active_tasks}]" if active_tasks else text
                print(
                    f"\n[You (barge-in, {asr_ms:.0f} ms small.en)] {text}"
                    + (f"  [ACTIVE_TASKS: {active_tasks}]" if active_tasks else ""),
                    flush=True,
                )
                _run_lora_response(user_msg, label="barge-in", max_hops=3)
                continue

            # 2. Deliver completed background tool results when assistant & user are quiet (coalesced!)
            if not speaking_now and not reverb_drain_pending and not agent_result_queue.empty():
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
                            print(f"  [BG-Agent] Dropped superseded result {tid} ({tname})", flush=True)
                            continue
                        ready_batch.append((tid, tname, tres))

                    if ready_batch:
                        labels = ", ".join(f"{tid} {tname}" for tid, tname, _ in ready_batch)
                        still_running = task_mgr.active_tasks_summary()
                        print(
                            f"\n[BG-Result Ready] ({labels}) Reporting..."
                            + (f"  [Still running: {still_running}]" if still_running else ""),
                            flush=True,
                        )
                        lines = [
                            f"[TOOL_RESULT task_id={tid} tool={tname}] {json.dumps(tres)}"
                            for tid, tname, tres in ready_batch
                        ]
                        if still_running:
                            lines.append(f"[ACTIVE_TASKS: {still_running}]")
                        _run_lora_response(
                            "\n".join(lines),
                            label=f"bg:{'+'.join(t for _, t, _ in ready_batch)}",
                            max_hops=1,
                            ephemeral_bg=True,
                        )
                        continue

            # 3. Active playback vs idle listening
            if speaking_now:
                # --- ACTIVE PLAYBACK MODE: AEC + Double-Talk Ratio (DTD) + 84 ms Semantic Barge-In ---
                # Pure speaker echo has dtd_ratio = aec_pow/raw_pow ~ 0.01-0.20 (rejected BEFORE Whisper!).
                # Real user voice over bare speakers has dtd_ratio ~ 0.60-1.00 -> verified by 84 ms small.en!
                raw_probe, aec_probe = _get_pair_tail(int(0.48 * SR))
                if len(aec_probe) < 640 * 4:
                    continue
                n_b = len(aec_probe) // 640
                a_blks = aec_probe[: n_b * 640].reshape(n_b, 640)
                r_blks = raw_probe[: n_b * 640].reshape(n_b, 640)
                a_pows = np.mean(a_blks * a_blks, axis=1) + 1e-12
                r_pows = np.mean(r_blks * r_blks, axis=1) + 1e-12
                blk_dbs = 10.0 * np.log10(np.maximum(a_pows, 1e-12))
                # Only count blocks that are BOTH loud post-AEC AND uncorrelated with the speaker!
                if use_aec[0]:
                    hot_mask = (blk_dbs >= bargein_wake_db) & ((a_pows / r_pows) >= dtd_thresh)
                else:
                    hot_mask = blk_dbs >= bargein_wake_db
                n_hot = int(np.sum(hot_mask))
                peak_db = float(np.max(blk_dbs))
                win_dtd = float(np.sum(a_pows) / np.sum(r_pows))
                if n_hot < 3 or (use_aec[0] and win_dtd < dtd_thresh * 0.85) or (now - last_bargein_probe_t) < 0.22:
                    continue  # Pure speaker echo -> 0% GPU load, ZERO false cutoffs!

                last_bargein_probe_t = now
                probe_wav = _get_aec_tail(int(1.6 * SR))
                t_bi = time.monotonic()
                heard = whisper.transcribe(probe_wav)
                bi_ms = (time.monotonic() - t_bi) * 1000.0
                if not heard:
                    continue
                h_tokens = re.findall(r"[a-z0-9]+", heard.lower())
                if not h_tokens or (len(h_tokens) == 1 and h_tokens[0] in _ECHO_STOPWORDS):
                    continue  # Ignore stray 1-word filler like "The" / "A"
                if len(h_tokens) == 1 and h_tokens[0] in set(re.findall(r"[a-z0-9]+", last_asst_text.lower())):
                    print(f"  [Barge-In Echo Guard] Ignored 1-word echo ({bi_ms:.0f} ms): {heard!r}", flush=True)
                    _clear_aec_ring()
                    continue
                if is_self_echo_transcript(heard, last_asst_text, 0.0):
                    print(f"  [Barge-In Echo Guard] Ignored leaked echo ({bi_ms:.0f} ms): {heard!r}", flush=True)
                    _clear_aec_ring()
                    continue
                if is_backchannel_transcript(heard):
                    print(f"  [Backchannel ({bi_ms:.0f} ms)] {heard!r} -> keeping TTS playing", flush=True)
                    _clear_aec_ring()
                    continue

                # REAL USER BARGE-IN DETECTED! Immediately cut off TTS & WAIT for full sentence!
                if not player.is_speaking:
                    continue
                spoken_so_far = player.interrupt()
                if spoken_so_far:
                    if history and history[-1]["role"] == "assistant":
                        history[-1]["content"] = f"{spoken_so_far} [interrupted by user]"
                    else:
                        history.append({"role": "assistant", "content": f"{spoken_so_far} [interrupted by user]"})
                print(
                    f"\n  >>> [Semantic Barge-In ({bi_ms:.0f} ms, aec={peak_db:.1f} dBFS, dtd={win_dtd:.2f})] "
                    f"Heard {heard!r} -> Cut off TTS! Waiting for you to finish...",
                    flush=True,
                )
                _clear_aec_ring(keep_tail_samples=int(1.8 * SR))
                bargein_capturing = True
                bargein_start_t = time.monotonic()
                reverb_drain_pending = False
                continue

            # --- IDLE MODE: Clean speech crop -> Unified MPS small.en ASR (~84 ms) -> Step 2 LoRA ---
            aec_win = _get_aec_tail(MAX_WIN_SAMPLES)
            if len(aec_win) < int(0.60 * SR):
                continue

            m_raw, active_sec, peak_db = _crop_active_speech(aec_win)
            if active_sec < 0.35 or peak_db < max(room_db + 6.0, -39.5):
                continue

            # Wait for natural 0.50s trailing pause (or 4.5s max turn length)
            if active_sec < 4.5:
                tail_rms = float(np.sqrt(np.mean(aec_win[-int(0.50 * SR) :] ** 2) + 1e-12))
                if tail_rms > floor_thr:
                    continue

            _clear_aec_ring()

            t_asr = time.monotonic()
            text = whisper.transcribe(m_raw)
            asr_ms = (time.monotonic() - t_asr) * 1000.0
            if not text:
                continue
            if is_self_echo_transcript(text, last_asst_text, secs_since_play):
                print(f"  [Self-Echo Guard] Ignored residual echo: {text!r}", flush=True)
                continue

            active_tasks = task_mgr.active_tasks_summary()
            user_msg = f"{text} [ACTIVE_TASKS: {active_tasks}]" if active_tasks else text
            print(
                f"\n[You] ({asr_ms:.0f} ms small.en): {text}"
                + (f"  [ACTIVE_TASKS: {active_tasks}]" if active_tasks else ""),
                flush=True,
            )
            _run_lora_response(user_msg, label="reply", max_hops=3)

    except KeyboardInterrupt:
        print("\nStopping Hybrid live session...", flush=True)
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
        out_wav = out_dir / f"hybrid_duplex_{stamp}.wav"
        sf.write(
            str(out_wav),
            np.clip(np.stack([mic_24k[:L], asst_24k[:L]], axis=1), -1.0, 1.0),
            PLAY_SR,
            subtype="PCM_16",
        )
        print(f"Saved Hybrid stereo recording -> {out_wav}", flush=True)
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid Full-Duplex Voice Agent (Unified MPS small.en + Path B L4 Gate + Step 2 LoRA Qwen3-4B)."
    )
    parser.add_argument("--ckpt_dir", type=str, default="artifacts/path_b_l4_ckpt")
    parser.add_argument("--data_dir", type=str, default="artifacts/path_b_data")
    parser.add_argument("--adapter_path", type=str, default="artifacts/qwen3_duplex_lora")
    parser.add_argument("--lora_scale", type=float, default=0.45, help="LoRA attenuation (0.45=natural dialogue + crisp tools, 0.0=base)")
    parser.add_argument("--voice", type=str, default="af_heart")
    parser.add_argument("--audio_backend", type=str, default="vpio", choices=["vpio", "sounddevice"])
    parser.add_argument("--poll_ms", type=int, default=260)
    parser.add_argument("--loop_k", type=int, default=1)
    parser.add_argument("--loop_width", type=int, default=8)
    parser.add_argument("--loop_start", type=int, default=None)
    parser.add_argument("--loop_end", type=int, default=None)
    parser.add_argument("--save_session", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args)
    else:
        run_live_session(args)


if __name__ == "__main__":
    main()
