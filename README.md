# Full-Duplex Local Voice Agent (Apple Silicon + Research Lab)

A **3.3 GB RAM**, local, **bare-speaker full-duplex voice agent** for Apple Silicon Macs — capable of natural mid-sentence interruption (`~60–90 ms` barge-in), backchannel tolerance (`"uh-huh"` / `"okay"`), **non-blocking parallel tool execution**, and dynamic BM25 tool discovery across 16+ live tools — **with zero cloud LLM/ASR/TTS API keys required**.

> **System vs. Model Framing:** The production pipeline (`live_hybrid_duplex.py`) is a **modular full-duplex voice *system*** orchestrating three specialized local models (`whisper-small.en` + `Qwen3-4B` + `Kokoro-82M`) over Apple hardware `VoiceProcessingIO` for reliable proper-noun accuracy and strict tool calling. For single-model end-to-end duplex exploration, this repo also includes two **native full-duplex *model* prototypes**: a Moshi-style dual-stream Mimi codec transformer (`model/looped_duplex.py`) and a zero-ASR `L=4` dual-stream audio-to-LLM projector (`model/l4_audio_projector.py`).

Also includes reproducible research code and honest benchmarks for:
- **Path B (Zero-ASR Audio-to-LLM):** Mid-layer (`L=4`) Ridge-initialized dual-stream audio projection directly into frozen 4-bit `Qwen3-4B`.
- **Step 3 (Zero-Finetuning Test-Time Compute):** Middle-layer transformer looping on 4-bit MLX `Qwen3-4B`.
- **Cloud Production Blueprint:** Deploying the exact same stack on NVIDIA L4 (`vLLM`/`SGLang` + `Kokoro` CUDA + WebRTC / Plivo India) at **`~$0.008–$0.015/min`** (`~₹0.65/min` in India).

---

## Architecture (Production Local Pipeline)

```mermaid
flowchart LR
    Mic["MacBook Mic + Bare Speakers"] <-->|"48 kHz CoreAudio HAL"| VPIO["Native Swift VoiceProcessingIO\n(audio/vpio_duplex.swift)\n-68 dBFS hardware AEC"]
    VPIO -->|"16 kHz clean PCM\n(40 ms frames)"| Barge["Semantic Barge-In & Backchannel\n(60-90 ms MPS small.en)"]
    Barge -->|"User utterance\n(85-110 ms ASR)"| Brain["4-Bit MLX Qwen3-4B\n(KV Prefix Cache + 0.45x LoRA)"]
    Brain <-->|"BM25 get_tools / execute / cancel\n(16+ async tools)"| Tools["AsyncTaskManager\n(Parallel Workers + Coalescing)"]
    Brain -->|"Streaming clauses"| TTS["Kokoro-82M\n(24 kHz local TTS)"]
    TTS -->|"24 kHz PCM + instant STOP"| VPIO
```

### Key Highlights
- **Hardware Bare-Speaker Echo Cancellation (`audio/vpio_duplex.swift`):** A 150-line standalone Swift bridge wrapping macOS `AVAudioEngine` + `VoiceProcessingIO` (the exact hardware AEC FaceTime/Zoom use), solving the undocumented macOS 9-channel aggregate tap quirk (`ch=9` → channel 0). Drops bare MacBook speaker bleed from `-28 dBFS` to **`-68.3 dBFS`** (quieter than room floor) with zero startup drift.
- **Unified MPS `whisper-small.en` FP16 (`~85–110 ms`):** One shared `openai/whisper-small.en` FP16 instance on Apple MPS delivers verbatim proper-noun ASR (`"Pune"`, `"Mumbai"`, `"Jalna"`, `"Denver"`, `"reefer"`, `"LD-4829"`) at `~3×` the speed of CPU `faster-whisper base.en`.
- **Semantic Barge-In + Backchannel Tolerance:** Never cuts off on coughs, pops, or backchannels (`"uh-huh"`, `"yeah"`, `"okay"`). Cuts off TTS in `<20 ms` on genuine speech, **waits** for you to finish your interrupting sentence, and pivots smoothly from `[interrupted by user]`.
- **Scalable 4-Tag Meta-Tool Protocol (`agents/background_worker.py`):** Instead of stuffing tool schemas into the prompt, the model discovers tools on demand via **BM25 + synonym expansion** (`get_tools` returning compact inline signatures `param*`/`optional?`), executes multiple background tasks in parallel (`execute` with `replace_active: false|true`), coalesces results, and supports selective `cancel`.
- **16 Ready-to-Use Tools (`agents/real_tools.py`):** Live Open-Meteo worldwide weather (zero API key), DuckDuckGo/Wikipedia web search, world clock, safe AST calculator, unit converter, real background countdown timers, persistent voice notes, Mac CPU/battery/disk status, workspace file search, highway route/HOS estimator, freight load board, and multi-stage deep research.
- **Persistent MLX KV Prefix Caching (`live_mac_duplex.py`):** Reuses KV states across meta-tool hops and consecutive turns (`kv=2285+12` → **`190–480 ms`** natural chat replies).

---

## Measured Benchmarks (Apple Silicon MacBook, 24 GB Unified RAM)

### 1. Live Full-Duplex Performance (`live_hybrid_duplex.py`)
| Metric | Measured Result |
|---|---|
| Total Memory Footprint | **`3.28 GB`** (`RSS=1.17 GB` + `MLX=2.11 GB`) |
| Bare-Speaker Echo Floor (`VoiceProcessingIO`) | **`-68.3 dBFS`** median (vs `-66.2 dBFS` quiet room) |
| Live Barge-In Detection Latency | **`58–89 ms`** (0 false self-cutoffs) |
| `whisper-small.en` FP16 MPS ASR | **`81–115 ms`** (`4/4` verbatim on Indian & US cities) |
| LLM Reply Latency (KV-cached chat) | **`190–480 ms`** |
| LLM Tool Dispatch (cached / 2-hop) | **`580–800 ms`** / **`~1.1s`** |
| Live Open-Meteo Weather Tool | **`1.3–1.7s`** end-to-end (Pune, Mumbai, Jalna, Denver) |

### 2. Research Track — Path B: Zero-ASR Mid-Layer (`L=4`) Audio-to-LLM (`train_path_b_l4_duplex.py`)
Injecting dual-stream `(mic, asst, mic-asst)` features from frozen `whisper-small.en` encoder (decoder deleted) into Layer 4 of frozen 4-bit `Qwen3-4B` via a Ridge-initialized `7.0M`-param projector:

| Evaluation Benchmark | Score |
|---|---|
| Neural AEC (`<WAIT />` on pure speaker echo/silence) | **`25/25 (100.0%)`** |
| Backchannel Detection (`<CONTINUE />`) | **`12/12 (100.0%)`** |
| Barge-In Detection (`<STOP />`, unseen human speakers thru echo) | **`15/15 (100.0%)`** |
| Unseen LibriSpeech Human Word-F1 (Clean / Thru-Echo) | **`84.1%`** / **`65.7–74.9%`** |
| Held-Out Unseen Spoken QA (Zero Transcripts) | **`21/30 (70.0%)`** *(up from `16.7%` zero-grad Ridge)* |

### 3. Research Track — Step 3: Zero-Finetuning Middle-Layer Looping (`bench_mlx_looping.py`)
| Configuration (`Qwen3-4B-Instruct-2507-4bit`) | Reasoning (8) | Agent (5) | Total (13) | Speed |
|---|---|---|---|---|
| Base `k=1` (36L) | 4/8 | 3/5 | 7/13 | 77.6 tok/s |
| Step 2 LoRA `k=1` (36L) | 5/8 | **5/5** | 10/13 | **84.8 tok/s** |
| Step 2 LoRA + `mid8_k2 [12:20]` (44L) | 5/8 | **5/5** | 10/13 | 69.1 tok/s |
| Step 2 LoRA + `mid8_k3 [14:22]` (52L) | **6/8** | 4/5 | 10/13 | 60.5 tok/s |

---

## Quick Start (macOS Apple Silicon — 3 Minutes)

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Requires Xcode Command Line Tools (`swiftc`) for the native macOS `VoiceProcessingIO` bridge — auto-compiled on first run.)*

### 2. Run Automated Tests
```bash
# Fast unit tests (AEC, BM25 16-tool registry, parallel direct-tool dispatch, shapes, Option B)
pytest tests/ -v
```

### 3. Start Talking (Zero Pre-Trained Checkpoints Required!)
`live_hybrid_duplex.py` works out of the box with base `mlx-community/Qwen3-4B-Instruct-2507-4bit` (downloaded automatically from Hugging Face), or automatically attaches `artifacts/qwen3_duplex_lora` if you train the optional Step 2 LoRA:

```bash
# Default: Apple native hardware VoiceProcessingIO + 84 ms MPS small.en + MLX Qwen3-4B + Kokoro-82M
python live_hybrid_duplex.py --voice af_heart --save_session

# Optional: force pure base Qwen3 (no LoRA) or adjust LoRA attenuation
python live_hybrid_duplex.py --lora_scale 0.0

# Optional: software PartitionedBlockAEC fallback (e.g. non-VPIO testing)
python live_hybrid_duplex.py --audio_backend sounddevice
```

### 4. Register Your Own Tool in 10 Lines
```python
from agents.background_worker import build_default_task_manager

mgr = build_default_task_manager()
mgr.register_tool(
    name="check_order",
    fn=lambda args, cancel_ev, progress_cb=None: {"order_id": args["order_id"], "status": "shipped"},
    category="orders",
    tags=["order", "tracking", "shipping", "package"],
    description="Look up shipment tracking status by order ID.",
    parameters={"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    example_params={"order_id": "ORD-9021"},
)
```
The model automatically discovers `check_order` via BM25 `get_tools` and runs it asynchronously without modifying any system prompts or retraining!

---

## Honest Engineering Lessons Learned

What broke along the way — and why the final design looks the way it does:

1. **PortAudio (`sounddevice`) + Software NLMS AEC drifts on macOS:** Our pure-NumPy Partitioned-Block NLMS AEC (`audio_aec.py`) achieved `+13 to +16 dB` held-out ERLE at calibration, yet drifted out of sample alignment during live multi-turn macOS playback (`dtd = 2.13–2.54`). Switching to native macOS **`AVAudioEngine` + `VoiceProcessingIO`** solved bare-speaker echo permanently (`-68.3 dBFS`).
2. **macOS `VoiceProcessingIO` exposes a 9-channel aggregate tap (`ch=9`):** `AVAudioConverter` silently outputs zeros (`-120 dBFS`) if asked to downmix `9ch → 1ch` directly. Reading `floatChannelData[0]` (the hardware-echo-cancelled mono voice stream) and performing exact 3:1 downsampling (`48 kHz → 16 kHz`) fixed it cleanly.
3. **Why pure audio-in (Path B) missed real bare-speaker barge-ins despite 100% synthetic eval:** Path B's L4 projector achieved `100%` Neural AEC and `100%` Barge-In on synthetic `+12 dB` SNR mixes, but real bare MacBook speakers have only `+3 to +5 dB` raw barge-in SNR — making L4 stay stuck on `<WAIT />`. Also, attaching Step 2 LoRA broke L4 gate accuracy (`8/8 → 1/8`), requiring instant `<0.1 ms` `LoRALinear.scale = 0.0` toggling when using L4.
4. **Qwen3-4B-Instruct-2507 Jinja template `<think>` bug under stock `mlx_lm lora`:** Stock `mlx_lm lora --mask-prompt` injected empty `<think>\n\n</think>` blocks into training targets while live generation omitted them. Custom masking in [train_qwen3_duplex_lora.py](train_qwen3_duplex_lora.py) fixed it, and attenuating LoRA to `0.45×` (`scale=6.3`) kept Qwen3's natural conversational variety without template overfitting.
5. **Never put concrete example values in system prompts or tool schemas:** Putting `"equipment": "flatbed"` in `find_loads.example_params` made the 4B model guess `"flatbed"` when the user omitted truck type, and putting `"Grabbing Mumbai now."` in a prompt rule made it say `"Mumbai"` when asked about `"Pune"`.

---

## Repository Map

| Path | Role |
|---|---|
| `live_hybrid_duplex.py` | **Main live full-duplex voice agent** (Apple VPIO + Unified MPS `small.en` + KV-cached MLX `Qwen3-4B` + Kokoro-82M) |
| `audio/vpio_duplex.swift`, `audio/vpio_client.py` | Standalone native macOS CoreAudio `VoiceProcessingIO` hardware AEC bridge |
| `agents/background_worker.py` | Scalable BM25 meta-tool registry (`get_tools`, `get_tool_detail`, `execute`, `cancel`), parallel runner & `ToolAwareClauseParser` |
| `agents/real_tools.py` | 12 real zero-API-key tools (live Open-Meteo weather, DuckDuckGo/Wiki, clock, math, units, timers, notes, Mac status, files, routes) |
| `live_mac_duplex.py` | `MLXTextAgentLLM` (with persistent KV prefix caching), `StreamingAudioPlayer`, and `run_text_meta_turn` |
| `audio_aec.py` | Pure-NumPy Partitioned-Block Frequency-Domain NLMS AEC (`+15.8 dB` ERLE offline / fallback) |
| `model/l4_audio_projector.py`, `train_path_b_l4_duplex.py`, `live_path_b_duplex.py` | **Research (Path B):** Zero-ASR L4 dual-stream Ridge-init audio projector |
| `train_qwen3_duplex_lora.py`, `data/generate_nonblocking_lora_data.py` | **Training (Step 2):** Clean Qwen3 multi-task non-blocking LoRA trainer |
| `model/mlx_loop_wrapper.py`, `bench_mlx_looping.py` | **Research (Step 3):** Zero-finetuning middle-layer transformer looping benchmark |
| `docs/ARCHITECTURE.md` | Deep dive into audio bridge, KV caching, BM25 meta-tools, and Path B research |
| `docs/CLOUD_DEPLOYMENT.md` | Production cloud deployment guide (WebRTC / LiveKit / Plivo India + vLLM/SGLang + landed cost model) |
| `paper/` | **Technical Paper (arXiv-ready LaTeX + PDF):** `main.tex`, `main.pdf`, `eval_snr_cliff.py`, `eval_system_bench.py`, `make_figures.py`, `results/*.json`, `figures/*.pdf` |
| `tests/` | Automated pytest suite (`15/15` passing) |

---

## Technical Paper & Reproducibility
- **[Technical Paper PDF](paper/main.pdf)** — *"Bridging the Sim-to-Real Gap in Local Full-Duplex Tool-Using Voice Agents: Mid-Layer Dual-Stream Audio Projection vs. Hardware-AEC Modular Pipelines"* (`paper/main.tex`, `paper/references.bib`)
- Reproduce all paper numbers and vector figures:
  ```bash
  python paper/eval_snr_cliff.py      # Sim-to-real SNR cliff + LoRA interference -> paper/results/snr_cliff.json
  python paper/eval_system_bench.py   # BM25 16->64, hallucination, LoRA diversity, KV cache -> paper/results/system_bench.json
  python paper/make_figures.py        # Regenerate vector PDFs -> paper/figures/*.pdf
  ```

## Documentation
- **[Architecture Deep Dive](docs/ARCHITECTURE.md)**
- **[Cloud Deployment & Landed Cost Analysis (US & India / Plivo)](docs/CLOUD_DEPLOYMENT.md)**

## License
MIT — see [LICENSE](LICENSE).
