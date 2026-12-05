"""Clean Step 2 MLX LoRA trainer for Qwen3-4B non-blocking voice agent.

Why this tiny wrapper over `mlx_lm.lora.train_model` exists:
`Qwen3-4B-Instruct-2507-4bit`'s default Jinja `chat_template` unconditionally
inserts `<think>\\n\\n</think>\\n\\n` before the final assistant turn when called
on a full `messages` list, even though `add_generation_prompt=True` emits only
`<|im_start|>assistant\\n` (no `<think>`). Using stock `mlx_lm lora --mask-prompt`
therefore supervises `<think>\\n\\n</think>` into the Instruct model!

This script formats each unrolled `(prefix[:-1], prefix[-1])` example to match
live inference byte-for-byte:
    prompt = tokenizer.apply_chat_template(prefix[:-1], tokenize=False, add_generation_prompt=True)
    target = prefix[-1]["content"] + "<|im_end|>\\n"
and masks loss strictly to `target` tokens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import types
from typing import Any, Dict, List, Tuple

from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.utils import load


class CleanQwenChatDataset:
    """Prompt-masked chat dataset matching live Qwen3-Instruct inference (no <think> injection)."""

    def __init__(self, rows: List[Dict[str, Any]], tokenizer: Any):
        self._rows = rows
        self.tokenizer = tokenizer

    def process(self, row: Dict[str, Any]) -> Tuple[List[int], int]:
        msgs = row["messages"]
        assert msgs[-1]["role"] == "assistant", "Each unrolled row must end with an assistant turn."
        prompt_text = self.tokenizer.apply_chat_template(
            msgs[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = prompt_text + msgs[-1]["content"] + "<|im_end|>\n"
        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)
        return (full_ids, len(prompt_ids))

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._rows[idx]

    def __len__(self) -> int:
        return len(self._rows)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Step 2 non-blocking voice-agent LoRA for Qwen3-4B (MLX).")
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--data", type=str, default="artifacts/qwen3_duplex_lora_data")
    parser.add_argument("--adapter_path", type=str, default="artifacts/qwen3_duplex_lora")
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=4e-5)
    parser.add_argument("--num_layers", type=int, default=16)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=float, default=14.0)
    parser.add_argument("--steps_per_report", type=int, default=10)
    parser.add_argument("--steps_per_eval", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args_cli = parser.parse_args()

    adapter_dir = Path(args_cli.adapter_path)
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)

    data_dir = Path(args_cli.data)
    train_rows = _load_jsonl(data_dir / "train.jsonl")
    valid_rows = _load_jsonl(data_dir / "valid.jsonl")

    print(f"Loading {args_cli.model}...")
    model, tokenizer = load(args_cli.model)

    train_set = CleanQwenChatDataset(train_rows, tokenizer)
    valid_set = CleanQwenChatDataset(valid_rows, tokenizer)

    # Sanity-check first example formatting so we guarantee zero <think> leakage
    sample_ids, sample_off = train_set.process(train_rows[0])
    target_preview = tokenizer.decode(sample_ids[sample_off:])
    assert "<think>" not in target_preview, f"Unexpected <think> in target: {target_preview!r}"
    print(
        f"Dataset ready: train={len(train_set)}, valid={len(valid_set)} | "
        f"sample target ({len(sample_ids) - sample_off} toks): {target_preview!r}"
    )

    cfg = dict(CONFIG_DEFAULTS)
    cfg.update(
        {
            "model": args_cli.model,
            "train": True,
            "data": str(data_dir),
            "seed": args_cli.seed,
            "num_layers": args_cli.num_layers,
            "batch_size": args_cli.batch_size,
            "iters": args_cli.iters,
            "val_batches": max(1, len(valid_set) // args_cli.batch_size),
            "learning_rate": args_cli.learning_rate,
            "steps_per_report": args_cli.steps_per_report,
            "steps_per_eval": args_cli.steps_per_eval,
            "save_every": args_cli.save_every,
            "adapter_path": str(adapter_dir),
            "max_seq_length": 1536,
            "grad_checkpoint": True,
            "mask_prompt": True,
            "lora_parameters": {"rank": args_cli.rank, "dropout": 0.08, "scale": args_cli.scale},
        }
    )
    train_args = types.SimpleNamespace(**cfg)
    train_model(train_args, model, train_set, valid_set)
    print(f"Saved clean Step 2 LoRA adapter -> {adapter_dir}")


if __name__ == "__main__":
    main()
