# Zero-Gradient Mid-Layer Speech Alignment & Local Full-Duplex Voice Agent

> **Paper PDF:** [Zero-Gradient Mid-Layer Speech Alignment for Local Full-Duplex Tool-Using Voice Agents](paper/main.pdf) (`paper/main.tex`, 8 pages, arXiv-ready)

A **3.45 GB RAM**, local, **bare-speaker full-duplex tool-using voice agent** for Apple Silicon Macs — featuring **zero-gradient mid-layer Ridge speech alignment** (Whisper encoder only, **ASR text decoder deleted from RAM**), native macOS **`VoiceProcessingIO`** hardware echo cancellation (`-68.3 dBFS` echo floor, `100%` bare-speaker barge-in recall), asynchronous **`<tool_call>`** live tool workers, and streaming **`Kokoro-82M`** TTS — plus our modular ASR fallback (`live_hybrid_duplex.py`) for exact proper-noun dictation.

---

## Core Idea (In Plain English)

Most Speech-LLMs project frozen audio features into the LLM's input embeddings (layer `L=0`) and train that bridge with gradient descent over thousands of hours of speech.

- At **`L=0`**, token embeddings act like a sharp, discrete dictionary of word IDs — a single linear matrix fails (**6.7–23.3% QA**).
- Just **3 to 8 layers deeper**, the LLM has mixed words into smooth meaning. At that depth, Whisper's frozen audio features and a frozen 4-bit LLM's hidden states **already line up through one closed-form Ridge regression matrix** solved in **2.42 seconds with zero gradient steps**.

### Four Headline Findings (All Reproducible on One MacBook)

| Finding | Measured Result (Zero Gradient Steps) |
|---|---|
| **1. Depth beats training** | `L=3` closed-form Ridge (`2.42 s`, 0 steps) hits **76.7% spoken QA** on frozen 4-bit `Qwen3.5-4B` ($p=3.5\times10^{-8}$ vs. `L=0` 6.7%), beating a 30-epoch `L=0` 2-layer MLP (10.0%) by **+66.7 pp**. Freezing Ridge under a zero-init residual MLP beats random MLP by **+56.7 pp QA at Epoch 3** (`5.2 s`). |
| **2. Architecture sets the sweet spot** | Hybrid linear-attention models (`Qwen3.5-4B/2B`) peak early (`L=3–4`) and excel at semantic QA (**76.7% QA**). Pure-GQA models (`Qwen3-4B`, `Llama-3.2-3B`) peak deeper (`L=6–8`) and excel at verbatim copy (**80.0% unseen-speaker Word F1**) and intent routing (**100% / 10/10** on `Llama-3.2-3B`). |
| **3. Encoders & audiobooks transfer for free** | Upgrading the frozen Whisper encoder (`base.en` → `small.en` → `large-v3-turbo`) adds **+40.0 pp QA**. Fitting strictly on **10,927 LibriSpeech audiobooks** (0 TTS, 0 QA prompts) yields **73.3% QA** and **80.0% Word F1**, and suffers **0.0 pp QA drop at `+10 dB`** pink noise (zero noise training). |
| **4. Keep AEC in hardware, not inside the LLM** | A trained `6.9M`-param neural `L=4` echo-cancelling projector (Path B) drops from 100% in-distribution to **0% (0/60)** under a 145 ms MacBook room IR and spikes to **100% echo FPR** with active text-LoRA. Wrapping frozen `L=3` Ridge in Apple kernel **`VoiceProcessingIO`** gives **100% (140/140)** barge-in recall and **0%** echo FPR. |

---

## Live Architecture (Zero-ASR Hands-Free Agent — `live_ridge_duplex.py`)

```mermaid
flowchart LR
    Mic["MacBook Mic + Bare Speakers\n(no headset)"] <-->|"48 kHz CoreAudio"| VPIO["Apple VoiceProcessingIO\n(audio/vpio_duplex.swift)\nch=9 -> ch0 | -68.3 dBFS echo"]
    VPIO -->|"16 kHz AEC PCM\n(160 ms barge-in VAD)"| Enc["Whisper-large-v3-turbo\nENCODER ONLY\n(decoder deleted!)"]
    Enc -->|"5120-d pooled frames"| Ridge["Closed-Form L=3 Ridge\nW = (X^T X + lI)^-1 X^T Y\n0 grads | 0.4-7.8 ms"]
    Ridge -->|"Overwrite user span\nat L=3 (1st Full Attn)"| LLM["Frozen 4-bit MLX Qwen3.5-4B\n(Zero LoRA | 3.45 GB total RAM)"]
    LLM -->|"Token #1 <tool_call>"| Tools["Async Tool Workers\n(weather, clock, web, timer,\nnotes, Mac status, loads)"]
    LLM -->|"Streaming clauses"| TTS["Kokoro-82M\n(24 kHz streaming TTS)"]
    TTS -->|"24 kHz PCM + <20 ms mute"| VPIO
```

### Live Verification (`live_ridge_duplex.py`, 3.45 GB Unified RAM)
- **Automated `--self_test`:** **7/7 pass** (`2/2` direct QA in `173–343 ms` text; `5/5` token-#1 `<tool_call>` JSON dispatch across weather, clock, Mac status, timer, and freight loads with zero refusal tokens).
- **Real bare-MacBook hands-free sessions:** Direct QA (`365–447 ms` text), zero-shot multilingual query (*"Can you understand Tamil?"* → *"Yes, I can understand and respond in Tamil."* despite English-only fitting), live Open-Meteo weather (New York, Mumbai), live clocks (New York, Tokyo in `0.01 s`, skipping filler acks), and instant `<20 ms` bare-speaker barge-ins (`0.87–1.29 s` full-voice TTFA including Kokoro TTS).
- **Honest limits documented in paper Section 5.6:** Multi-turn DeltaNet drift (fixed via clean position-matched single-turn frames), uniform-bin smearing on isolated 1-word fragments, and semantic-neighborhood blur vs. full ASR cascades on rare proper nouns. For exact proper-noun dictation, use the companion modular pipeline (`live_hybrid_duplex.py`).

---

## Quick Start (Apple Silicon Mac)

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Requires Xcode Command Line Tools (`swiftc`) to auto-compile `audio/vpio_duplex.swift` on first run.)*

### 2. Run Tests
```bash
python -m pytest tests/ -v
```

### 3. Run the Zero-ASR Mid-Layer Ridge Voice Agent (`live_ridge_duplex.py`)
```bash
# Step A: Fit the closed-form L=3 Ridge checkpoint (~3 min streaming on Apple Silicon, 0 gradient steps)
python exp_ridge_scale_28k.py

# Step B: Verify automated 7-prompt zero-ASR QA + live tool calling
python live_ridge_duplex.py --self_test

# Step C: Start hands-free bare-speaker full-duplex conversation + live tools
python live_ridge_duplex.py
```

### 4. Or Run the Modular Hardware-AEC Pipeline (`live_hybrid_duplex.py`)
Works immediately out-of-the-box with no Ridge checkpoint required (`whisper-small.en` MPS FP16 + 4-bit `Qwen3-4B` + BM25 16-tool registry + Kokoro-82M in `3.28 GB` RAM):
```bash
python live_hybrid_duplex.py --voice af_heart --save_session
```

---

## Reproduce Paper Benchmarks & Figures

All numbers in [paper/main.pdf](paper/main.pdf) come directly from these standalone scripts:

```bash
python exp_ridge_scale_ablation.py    # Table 1A: L=0..6 depth & shrinkage calibration (Qwen3.5-4B & Qwen3-4B)
python exp_ridge_cross_family.py      # Table 1B: Cross-size & cross-family (Qwen3.5-2B & Llama-3.2-3B)
python exp_ridge_encoder_scaling.py   # Table 2A & Fig 2a: Frozen Whisper scaling (base.en -> small.en -> turbo)
python exp_ridge_scale_28k.py         # Table 2B-C & Fig 2b-c: Streaming Gram scaling (N=11,207) + Pure LibriSpeech (0 TTS)
python exp_ridge_vs_mlp.py            # Table 3 & Fig 3: Closed-form Ridge vs. 30-epoch MLPs & Frozen-Ridge warm-start
python exp_ridge_snr_cliff.py         # Table 4A & Fig 4a: Zero-noise-fit 1/f pink-noise SNR stress test
python paper/eval_snr_cliff.py        # Table 4B & Fig 4b: Bare-speaker 145 ms room IR (Apple VPIO vs. Path B + LoRA)
python paper/generate_figures.py      # Regenerate all 4 vector PDFs -> paper/figures/*.pdf
```

---

## Repository Map

| Path | Role |
|---|---|
| `live_ridge_duplex.py` | **Live Zero-ASR Full-Duplex Agent** (Apple VPIO + `Whisper-turbo` encoder only + `L=3` Ridge + 4-bit `Qwen3.5-4B` + `<tool_call>` async workers + Kokoro-82M) |
| `demo_ridge_live.py` | Interactive push-to-talk zero-ASR `L=3` Ridge sandbox (`/qa`, `/repeat`, `/both`, `/1280`, `/5120`) |
| `live_hybrid_duplex.py` | **Modular Full-Duplex Agent** (Apple VPIO + MPS `whisper-small.en` + KV-cached `Qwen3-4B` + BM25 16-tool worker + Kokoro-82M) |
| `audio/vpio_duplex.swift`, `audio/vpio_client.py` | Standalone 82 KB native macOS CoreAudio `VoiceProcessingIO` hardware AEC bridge (`ch=9 -> ch0`) |
| `agents/background_worker.py`, `agents/real_tools.py` | Async parallel tool runner + 16 zero-API-key tools (weather, clock, web/wiki, timers, notes, Mac status, freight loads) |
| `exp_ridge_*.py`, `exp_qwen35_ridge.py` | Reproducible zero-gradient mid-layer Ridge benchmark suite (scaling, cross-family, MLP warm-start, SNR cliff) |
| `paper/` | **Flagship Technical Paper (arXiv-ready):** `main.tex`, `main.pdf`, `references.bib`, `generate_figures.py`, `figures/*.pdf` |
| `model/`, `train_path_b_l4_duplex.py` | Path B neural `L=4` dual-stream AEC & looped-transformer research baselines |
| `docs/ARCHITECTURE.md`, `docs/CLOUD_DEPLOYMENT.md` | System architecture notes & single-L4 cloud telephony cost blueprint |
| `tests/` | Automated unit tests (`python -m pytest tests/ -v`) |

## Citation
```bibtex
@article{chandrasekaran2026zerogradient,
  title={Zero-Gradient Mid-Layer Speech Alignment for Local Full-Duplex Tool-Using Voice Agents},
  author={Chandrasekaran, Aswin},
  year={2026},
  url={https://github.com/aswincsekar/full-duplex-voice-agent}
}
```

## License
MIT — see [LICENSE](LICENSE).
