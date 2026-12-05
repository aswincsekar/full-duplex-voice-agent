"""PEFT LoRA Fine-Tuning Script for Gemma 4 E2B/E4B (Zero-VAD Full-Duplex + Generic Meta-Tools).

Freezes the 305M Conformer audio encoder and base LLM weights, training ONLY a lightweight
rank-16 LoRA adapter (~15-25M params) on audio-native full-duplex + generic meta-tool trajectories:
  - Silence / ambient noise / incomplete utterance -> `<WAIT />`
  - User backchannel ("uh-huh", "yeah") while speaking -> `<CONTINUE />`
  - Real barge-in while speaking -> `<STOP />` + pivot or `<TOOL name="execute" ... replace_active=true />`
  - Generic tool discovery & async execution (`get_tools` -> `get_tool_detail` -> `execute` -> `[TOOL_RESULT]`)
  - Mid-search cancellation -> `<TOOL name="cancel" args='{"task_id":"all"}' />`

Because the LoRA trains ONLY on the 3 generic meta-tools (`get_tools`, `get_tool_detail`, `execute`, + `cancel`),
it generalizes zero-shot to ANY new tools you register in `agents/background_worker.py` without retraining!

Usage:
  python train_gemma4_lora.py --model google/gemma-4-E2B-it --generate_demo_data --max_steps 60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForMultimodalLM, AutoProcessor
from peft import LoraConfig, get_peft_model

from data.generate_synthetic_bargein import TTSBackend
from live_gemma4_duplex import _resample_24k_to_16k
from live_gemma4_model_duplex import MODEL_DUPLEX_SYSTEM_PROMPT
from live_mac_duplex import MIC_SR, resolve_device


# Synthetic audio-native trajectories covering <WAIT />, <CONTINUE />, <STOP />, and generic meta-tools
DEMO_META_DUPLEX_DIALOGUES: List[List[Dict[str, Any]]] = [
    # 1. Pure silence / ambient noise -> <WAIT />
    [
        {"role": "user", "silence_sec": 1.0, "text": "[STATE: IDLE]"},
        {"role": "assistant", "text": "<WAIT />"},
    ],
    # 2. Incomplete mid-sentence pause -> <WAIT />
    [
        {"role": "user", "speech": "Hey, can you find me a load from...", "text": "[STATE: IDLE]"},
        {"role": "assistant", "text": "<WAIT />"},
    ],
    # 3. User backchannel while assistant is speaking -> <CONTINUE />
    [
        {
            "role": "user",
            "speech": "Uh huh, yeah.",
            "text": "[STATE: SPEAKING | CURRENTLY_SAYING: 'I found a flatbed load from Dallas to Atlanta']",
        },
        {"role": "assistant", "text": "<CONTINUE />"},
    ],
    # 4. Full generic meta-tool chain: get_tools -> get_tool_detail -> async execute -> [TOOL_RESULT]
    [
        {
            "role": "user",
            "speech": "Hey, can you find me a flatbed load from Dallas to Atlanta?",
            "text": "[STATE: IDLE]",
        },
        {
            "role": "assistant",
            "text": '<TOOL name="get_tools" args=\'{"query":"freight load"}\' />',
        },
        {
            "role": "user",
            "text": '[TOOL_META_RESULT tool=get_tools] {"tools":[{"name":"find_loads","description":"Search freight load boards by origin, destination, and equipment."}]}',
        },
        {
            "role": "assistant",
            "text": '<TOOL name="get_tool_detail" args=\'{"name":"find_loads"}\' />',
        },
        {
            "role": "user",
            "text": '[TOOL_META_RESULT tool=get_tool_detail] {"name":"find_loads","parameters":{"properties":{"origin":{"type":"string"},"destination":{"type":"string"},"equipment":{"enum":["flatbed","reefer","dry van"]}}}}',
        },
        {
            "role": "assistant",
            "text": 'On it, checking flatbed loads from Dallas to Atlanta right now. <TOOL name="execute" args=\'{"name":"find_loads","params":{"origin":"Dallas","destination":"Atlanta","equipment":"flatbed"},"replace_active":false}\' />',
        },
        {
            "role": "user",
            "text": '[TOOL_RESULT task_id=task_1 tool=find_loads] {"count":1,"loads":[{"load_id":"LD-4821","origin":"Dallas, TX","destination":"Atlanta, GA","equipment":"flatbed","rate_usd":2450,"pickup":"tomorrow at 8 AM","broker":"LoneStar Freight"}]}',
        },
        {
            "role": "assistant",
            "text": "I found one flatbed load from Dallas to Atlanta paying twenty four fifty with LoneStar Freight, picking up tomorrow at eight A M. Want me to put a hold on it?",
        },
    ],
    # 5. Mid-search barge-in updating criteria -> <STOP /> + execute(..., replace_active=true)
    [
        {
            "role": "user",
            "speech": "Wait stop, actually make that a reefer instead of a flatbed.",
            "text": "[STATE: SPEAKING | CURRENTLY_SAYING: 'On it, checking flatbed loads from Dallas' | ACTIVE_TASKS: task_1:find_loads]",
        },
        {
            "role": "assistant",
            "text": '<STOP /> Got it, switching that search to a reefer right now. <TOOL name="execute" args=\'{"name":"find_loads","params":{"origin":"Dallas","destination":"Atlanta","equipment":"reefer"},"replace_active":true}\' />',
        },
        {
            "role": "user",
            "text": '[TOOL_RESULT task_id=task_2 tool=find_loads] {"count":1,"loads":[{"load_id":"LD-4829","origin":"Dallas, TX","destination":"Atlanta, GA","equipment":"reefer","rate_usd":2890,"pickup":"tomorrow at 6 AM","broker":"ColdChain Express"}]}',
        },
        {
            "role": "assistant",
            "text": "ColdChain Express has a reefer load from Dallas to Atlanta for twenty eight ninety, picking up tomorrow at six A M. Should I hold it?",
        },
    ],
    # 6. Mid-search cancellation -> <STOP /> + cancel
    [
        {
            "role": "user",
            "speech": "Never mind, cancel that search.",
            "text": "[STATE: SPEAKING | CURRENTLY_SAYING: 'Checking loads from Los Angeles to Phoenix' | ACTIVE_TASKS: task_1:find_loads]",
        },
        {
            "role": "assistant",
            "text": '<STOP /> No problem, I cancelled that search. <TOOL name="cancel" args=\'{"task_id":"all"}\' /> Let me know whenever you need another lane.',
        },
    ],
]


def generate_demo_jsonl(data_dir: Path, tts_engine: str = "kokoro") -> Path:
    """Synthesize spoken user turns & silence clips to 16 kHz WAVs and write training JSONL."""
    data_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = data_dir / "train_dialogues.jsonl"

    tts = TTSBackend(engine=tts_engine)
    rng = np.random.default_rng(42)
    rows = []
    clip_idx = 0

    for d_idx, dlg in enumerate(DEMO_META_DUPLEX_DIALOGUES):
        out_turns = []
        for turn in dlg:
            if "speech" in turn:
                wav_24k, _ = tts.synthesize(turn["speech"], role="user")
                wav_16k = _resample_24k_to_16k(wav_24k)
                wav_file = audio_dir / f"user_{clip_idx:04d}.wav"
                sf.write(str(wav_file), wav_16k, MIC_SR, subtype="PCM_16")
                clip_idx += 1
                out_turns.append(
                    {"role": "user", "audio_path": str(wav_file.resolve()), "text": turn.get("text", "")}
                )
            elif "silence_sec" in turn:
                n = int(round(float(turn["silence_sec"]) * MIC_SR))
                # Very low ambient room noise (-55 dBFS)
                noise = (rng.standard_normal(n) * 0.0015).astype(np.float32)
                wav_file = audio_dir / f"silence_{clip_idx:04d}.wav"
                sf.write(str(wav_file), noise, MIC_SR, subtype="PCM_16")
                clip_idx += 1
                out_turns.append(
                    {"role": "user", "audio_path": str(wav_file.resolve()), "text": turn.get("text", "")}
                )
            else:
                out_turns.append({"role": turn["role"], "text": turn["text"]})
        rows.append({"id": f"dlg_{d_idx:03d}", "turns": out_turns})

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"[Data] Generated {len(rows)} zero-VAD duplex + meta-tool dialogues -> {jsonl_path}")
    return jsonl_path


class Gemma4AudioToolDataset(Dataset):
    def __init__(self, jsonl_path: Path) -> None:
        self.samples: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        assert self.samples, f"No samples found in {jsonl_path}"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def build_sft_batch(
    sample: Dict[str, Any],
    processor: Any,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": MODEL_DUPLEX_SYSTEM_PROMPT}]}
    ]
    audios: List[np.ndarray] = []

    for turn in sample["turns"]:
        content: List[Dict[str, Any]] = []
        if turn.get("audio_path"):
            wav, sr = sf.read(turn["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != MIC_SR:
                n_16 = int(round(len(wav) * (MIC_SR / sr)))
                wav = np.interp(
                    np.linspace(0.0, 1.0, n_16, dtype=np.float32),
                    np.linspace(0.0, 1.0, len(wav), dtype=np.float32),
                    wav,
                ).astype(np.float32)
            content.append({"type": "audio"})
            audios.append(wav)
        if turn.get("text"):
            content.append({"type": "text", "text": turn["text"]})
        messages.append({"role": turn["role"], "content": content})

    try:
        full_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
    except TypeError:
        full_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

    inputs = processor(
        text=full_prompt,
        audio=audios if audios else None,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"]
    labels = input_ids.clone()

    tokenizer = getattr(processor, "tokenizer", processor)
    audio_tok_id = getattr(tokenizer, "audio_token_id", None)
    if audio_tok_id is not None:
        labels[labels == audio_tok_id] = -100
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        labels[labels == pad_id] = -100

    inputs["labels"] = labels
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


def train_gemma4_lora(args: argparse.Namespace) -> Path:
    device = resolve_device(args.device)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32

    data_dir = Path(args.data_dir)
    jsonl_path = Path(args.train_jsonl) if args.train_jsonl else (data_dir / "train_dialogues.jsonl")
    if args.generate_demo_data or not jsonl_path.exists():
        jsonl_path = generate_demo_jsonl(data_dir, tts_engine=args.tts)

    dataset = Gemma4AudioToolDataset(jsonl_path)
    print(f"[Gemma4-LoRA] Loading {args.model} on {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(args.model, dtype=dtype).to(device)

    # Strictly freeze audio/vision encoders + base LLM weights
    for p in model.parameters():
        p.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    model.train()
    rng = random.Random(42)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            sample = dataset[rng.randrange(len(dataset))]
            batch = build_sft_batch(sample, processor, device)
            outputs = model(**batch)
            loss = outputs.loss / float(args.grad_accum)
            loss.backward()
            total_loss += float(outputs.loss.detach().item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()

        if step == 1 or step % 10 == 0 or step == args.max_steps:
            print(f"step {step:4d}/{args.max_steps} | loss {total_loss:.4f}", flush=True)

    model.save_pretrained(str(out_dir))
    print(f"\n[Gemma4-LoRA] Saved LoRA adapter -> {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Gemma 4 E2B/E4B for zero-VAD duplex + meta-tools.")
    parser.add_argument("--model", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--data_dir", type=str, default="artifacts/gemma4_meta_duplex_data")
    parser.add_argument("--train_jsonl", type=str, default=None)
    parser.add_argument("--generate_demo_data", action="store_true")
    parser.add_argument("--tts", type=str, default="kokoro")
    parser.add_argument("--output_dir", type=str, default="artifacts/gemma4_meta_lora")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=60)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    train_gemma4_lora(args)


if __name__ == "__main__":
    main()
