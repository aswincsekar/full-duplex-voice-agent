# Cloud Deployment & Landed Cost Guide (US & India)

All orchestration logic in this repository (`agents/background_worker.py`, `agents/real_tools.py`, `ToolAwareClauseParser`, `is_self_echo_transcript`, `is_backchannel_transcript`, and the `0.45×` fused `Qwen3-4B` adapter) ports directly to Linux/CUDA cloud servers. Only the Mac-local audio and inference backends change.

---

## 1. Mac → Cloud Component Mapping

| Layer | Local Mac | Cloud Production (CUDA) | Typical Latency |
|---|---|---|---|
| **Audio & AEC** | Native Swift `VoiceProcessingIO` | **Web/Mobile:** WebRTC (`LiveKit` / `Daily` / `Pipecat`) with **on-device client AEC** (`echoCancellation: true`)<br>**Phone (PSTN):** Carrier WebSocket (`Plivo Audio Streams` / `Twilio Media Streams`) — caller's handset already runs hardware AEC | `25–40 ms` |
| **ASR** | PyTorch `whisper-small.en` FP16 MPS (`~85 ms`) | `faster-whisper small.en` (CTranslate2 FP16/INT8) or **NVIDIA `Parakeet-TDT-0.6B-v2`** on CUDA (or Deepgram Nova-3) | `25–45 ms` |
| **LLM + KV Cache** | 4-bit MLX `Qwen3-4B` + `trim_prompt_cache` | **SGLang (RadixAttention)** or **vLLM (`--enable-prefix-caching`)** serving fused `Qwen3-4B-Instruct-2507` (FP8 / AWQ-4bit) | `50–90 ms` TTFB (`150+ tok/s`) |
| **Streaming TTS** | Kokoro-82M CPU | **Kokoro-82M CUDA/ONNX** on the same GPU (`<300 MB` VRAM) or Cartesia Sonic / ElevenLabs Flash | `15–25 ms` / clause |
| **Orchestrator** | Local Python loop | Async FastAPI / **LiveKit Agents** / **Pipecat** worker managing per-call `AsyncTaskManager` and WebSocket `clearAudio` barge-in | `<5 ms` |

> **Important AEC Rule for Cloud:** Never run software acoustic echo cancellation on a cloud server for WebRTC browser calls — network jitter breaks echo-path phase alignment. Always enable client-side WebRTC AEC (`echoCancellation: true`) on the browser/phone, or rely on handset AEC for PSTN calls.

---

## 2. Single-GPU Sizing (All-in-One NVIDIA L4 `24 GB`)

One **NVIDIA L4 (`24 GB` VRAM)** — e.g. AWS `g6.xlarge` (`~$0.805/hr` US, `~$0.98/hr` Mumbai `ap-south-1`), GCP `g2-standard-4`, Modal, or RunPod — fits the entire stack concurrently:

- `faster-whisper small.en` / `Parakeet-TDT`: `~1.0 GB` VRAM
- `Qwen3-4B` FP8/AWQ (with fused `0.45×` LoRA): `~5.0 GB` weights + `~14 GB` paged KV cache
- `Kokoro-82M` CUDA/ONNX: `~0.3 GB` VRAM
- **Capacity:** **~15–25 concurrent full-duplex voice calls** per L4 GPU (`~220–320 ms` total mouth-to-ear latency).

---

## 3. Realistic Landed Cost Per Minute (Including Telephony)

Assumes realistic **35% average GPU utilization** (~7 avg concurrent calls per L4 GPU, leaving 3× burst headroom) plus **10–15% carrier pulse-rounding overhead**.

### United States (`+1` Calls)

| Setup | AI Compute | Bridge / Stream | Telephony | Landed Total / Min |
|---|---|---|---|---|
| **US Inbound (Telnyx/Twilio SIP + self-hosted LiveKit)** | `$0.0019` | `$0.0005` | `$0.0032–$0.0045` | **`~$0.008 – $0.011 / min`** |
| **US Outbound (Telnyx/Twilio SIP + self-hosted LiveKit)** | `$0.0019` | `$0.0005` | `$0.0050–$0.0070` | **`~$0.011 – $0.015 / min`** |
| **US Fastest-to-Ship (Twilio Voice + Media Streams)** | `$0.0019` | `$0.0044` | `$0.0085–$0.0140` | **`~$0.018 – $0.024 / min`** |

### India (`+91` Calls via Plivo India + AWS Mumbai `ap-south-1`)

Plivo India bills domestic voice at **`₹0.38/min`** (`~$0.0044/min`) and includes **Plivo Audio Streams (bidirectional WebSocket) free** (with `clearAudio` barge-in support — no LiveKit or SIP server needed):

| Scenario | Landed Cost (INR / min) | Landed Cost (USD / min) |
|---|---|---|
| **Standard (35% GPU util, no noise cancel)** | **`~₹0.65 / min`** | **`~$0.0076 / min`** |
| **With Plivo Noise Cancellation (`+₹0.12/min`, ideal for road/mobile callers)** | **`~₹0.77 / min`** | **`~$0.0090 / min`** |
| **High-scale (60% util + Savings Plan Mumbai L4)** | **`~₹0.55 / min`** | **`~$0.0064 / min`** |
| *Reference: Managed Voice AI (Vapi/Retell + OpenAI + Twilio)* | *₹12 – ₹28 / min* | *$0.14 – $0.32 / min* |

*(Exclude/add 18% GST in India depending on B2B input tax credit; DID rental is ₹200/mo on Plivo.)*

---

## 4. Break-Even Volume & Scaling Rule
- **< 20,000 mins/month:** An always-on L4 (`~$585/mo` US / `~₹60,000/mo` Mumbai) sits mostly idle. Use **scale-to-zero serverless GPUs** (Modal / RunPod Serverless) to keep compute at `~$0.003–$0.005/min`.
- **> 25,000 mins/month:** Dedicated L4 autoscaling groups achieve the **`$0.007–$0.015/min`** landed economics above (one L4 serves `150,000–300,000 mins/month`).
- **India Accent / Hinglish Note:** For 8 kHz Indian PSTN calls with Hindi/Marathi/Hinglish code-switching, swap `whisper-small.en` → multilingual `whisper-small` / `whisper-large-v3-turbo` (`<60 ms` on L4 CUDA).
