# Architecture Deep Dive

This document explains the four technical building blocks behind the local full-duplex voice agent and the accompanying zero-ASR research experiments.

---

## 1. Native macOS `VoiceProcessingIO` Hardware AEC Bridge (`audio/vpio_duplex.swift`)

Running full-duplex voice on bare laptop speakers in Python (`sounddevice` / PortAudio) is notoriously fragile because macOS CoreAudio introduces variable hardware buffering (`140–200 ms`) plus nonlinear speaker EQ/limiting. Software NLMS filters lose phase alignment across turns and start amplifying residual echo (`dtd > 2.0`).

Our standalone Swift binary (`audio/vpio_duplex.swift` → `artifacts/vpio_duplex`) wraps Apple's native `AVAudioEngine` with `VoiceProcessingIO` enabled on **both** input and output:

1. **Unified AEC Graph:** Kokoro-82M 24 kHz PCM is scheduled onto an `AVAudioPlayerNode` connected to `engine.mainMixerNode` → `engine.outputNode`, while `engine.inputNode.setVoiceProcessingEnabled(true)` and `engine.outputNode.setVoiceProcessingEnabled(true)` lock both streams inside Apple's CoreAudio voice-processing HAL.
2. **Solving the macOS `ch=9` Tap Quirk:** On Apple Silicon Macs, `inputNode.installTap(format: nil)` delivers a 9-channel aggregate 48 kHz buffer (`ch=9`). Passing it to `AVAudioConverter(from: 9ch, to: 1ch)` outputs silence (`-120 dBFS`). Instead, we read `floatChannelData[0]` directly (the hardware-echo-cancelled mono voice stream) and downsample 3:1 (`48 kHz → 16 kHz`).
3. **Binary Framed IPC:**
   - `stdin`: `[uint8 cmd][uint32_le len][payload]` (`1=PLAY 24kHz float32`, `2=STOP instant barge-in`, `3=QUIT`)
   - `stdout`: `[uint8 0x01][uint8 is_playing][uint32_le nbytes][640 × float32]` (40 ms @ 16 kHz)
4. **Measured Echo Suppression:** Quiet room `-66.2 dBFS` → loud bare MacBook speakers **`-68.3 dBFS`** median (`peak -48.1 dBFS`), leaving user speech (`-15` to `-25 dBFS`) at **`+40 to +50 dB` SNR**.

---

## 2. Semantic Barge-In & Backchannel Tolerance (`live_hybrid_duplex.py`)

Pure VAD/energy barge-in cuts off on coughs, breaths, and backchannels (`"uh-huh"`, `"okay"`). Instead, we pair Apple hardware AEC with our shared **`~84 ms` MPS `whisper-small.en` FP16** decoder (`UnifiedWhisperMPS`):

1. **Fast Wake Check (`120 ms` poll while speaking):** When `>= 3` 40 ms blocks (`120 ms`) exceed `bargein_wake_db` (`-40 dBFS`), run `whisper.transcribe()` on the latest `1.6s` of hardware-AEC audio (~`60–90 ms` on MPS).
2. **Semantic Filtering:**
   - Non-speech Whisper tags (`[BLANK_AUDIO]`, `[End of Audio]`, `(music)`) or empty strings → **ignore**.
   - Single-word stopword or content-word self-echo against the current assistant turn (`is_self_echo_transcript`) → **ignore**.
   - Exact backchannels (`"uh-huh"`, `"yeah"`, `"okay"`, `"got it"`, `"mm-hmm"`, `"right"`) → **keep TTS playing**.
   - Genuine user speech → **instant `cmd=2` hardware cutoff**, enter `bargein_capturing`, wait for `0.55s` trailing silence so the user's full interrupting sentence is captured cleanly, then respond from `[interrupted by user]`.

---

## 3. Scalable Meta-Tool Protocol & Persistent MLX KV Prefix Caching

### BM25 Tool Discovery (`agents/background_worker.py`)
Hardcoding tool schemas into a 4B model's system prompt fails beyond ~6–8 tools. Instead, the prompt defines only **4 generic XML tags**:
- `<TOOL name="get_tools" args='{"query": "..."}' />` (instant `<1 ms` BM25 + synonym retrieval returning top-K tools + compact `param*`/`optional?` signatures)
- `<TOOL name="get_tool_detail" args='{"name": "..."}' />` (optional full JSON schema)
- `<TOOL name="execute" args='{"name": "...", "params": {...}, "replace_active": false}' />` (async background thread with live progress checkpoints)
- `<TOOL name="cancel" args='{"task_id": "task_1|all"}' />` (instant abort via `threading.Event`)

Key reliability features:
- **Silent meta-discovery hops:** `run_text_meta_turn` buffers spoken clauses until a hop completes without sync discovery tags, preventing multi-hop TTS chatter (*"Searching... Looking at... Checking..."*).
- **Direct tool-call fallback:** If the 4B model occasionally emits `<TOOL name="check_weather" args='...' />` directly instead of wrapping it in `execute`, `handle_meta_command` dispatches it transparently in parallel.
- **Result coalescing & superseding:** Multiple background tasks completing while the user/assistant is busy are batched into one `[TOOL_RESULT ...]` summary, while `superseded_task_ids` drops stale results from replaced/cancelled tasks.

### Persistent MLX KV Prefix Cache (`MLXTextAgentLLM` in `live_mac_duplex.py`)
Before each generation, `stream_once` computes the longest common prefix (`lcp`) between `self._cached_ids` and the new tokenized prompt, trims excess tokens with `mlx_lm.models.cache.trim_prompt_cache`, and feeds only the uncached suffix tokens. After generation (or cancellation), `self._cached_ids` is synced directly to `self._kv_cache[0].offset` so it can never desynchronize.

---

## 4. Research Track: Path B Mid-Layer (`L=4`) Dual-Stream Audio-to-LLM

In `model/l4_audio_projector.py` and `train_path_b_l4_duplex.py`, we explored bypassing Whisper's text decoder entirely:
- Encode `(mic, asst)` with frozen `openai/whisper-small.en` encoder (`768-d`), pool to `K=16` temporal slots.
- Project via `L4DualStreamAudioProjector` (`7.0M` params: Ridge-regression closed-form initialized linear base `768 → 2560` + zero-initialized `[mic, asst, mic - asst]` residual MLP + `K=16` positional embeddings).
- Inject the 16 projected vectors directly into the residual stream at **Layer 4** of frozen 4-bit `Qwen3-4B`.

### Key Research Findings
- **Mid-layer (`L=4–6`) vs input (`L=0`) / late (`L=28`):** Closed-form Ridge sweeps (`exp_l5_ridge_sweep.py`) confirmed `L=4–6` carries rich acoustic-to-semantic transfer (`90%` patched oracle, `50%` zero-grad intent) while `L=0` (`6.7%`) and `L=28` (`0%`) collapse.
- **3-stage training** (LibriSpeech 34 speakers + Kokoro duplex/echo mixes → QA polish → unseen human polish) reached **`100%` Neural AEC (`25/25`)**, **`100%` Backchannel (`12/12`)**, **`100%` Unseen Human Barge-In (`15/15`)**, **`84.1%` unseen speaker Word-F1**, and **`70.0%` unseen spoken QA**.
- **LoRA interference discovery:** Attaching a text-only LoRA adapter to `Qwen3-4B` collapsed L4 Neural AEC (`8/8 → 1/8`) and Barge-In (`6/6 → 0/6`); dynamically setting `LoRALinear.scale = 0.0` during L4 gate calls restored `100%` accuracy on a single 2.1 GB model in memory.
- **Sim-to-real SNR gap:** Synthetic barge-in training (`+12 dB` user-over-echo) proved too conservative for live bare MacBook speakers (`+3 to +5 dB`), motivating the hybrid Apple `VoiceProcessingIO` + MPS `small.en` production path.
