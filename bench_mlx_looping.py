"""Step 3 Benchmark: Zero-Finetuning Middle-Layer Looping (`k = 1, 2, 3`) on 4-Bit MLX Qwen3-4B.

Evaluates whether looping a contiguous block of middle transformer layers at inference time
(with ZERO retraining) improves or degrades:
  1. Multi-step math / logic reasoning accuracy
  2. Multi-turn voice-agent generic meta-tool + non-blocking state-tracking accuracy
  3. Exact TTFB, generation speed (tok/s), and output coherence (detecting repetition/collapse)

Usage:
  python bench_mlx_looping.py --adapter_path artifacts/qwen3_duplex_lora
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_sampler

from live_mac_duplex import SYSTEM_PROMPT
from model.mlx_loop_wrapper import apply_middle_layer_loop, restore_original_layers


# 10 diverse deterministic eval tasks (5 logic/reasoning + 5 voice-agent meta-tool & state-tracking)
REASONING_TASKS: List[Dict[str, Any]] = [
    {
        "id": "math_margin",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Answer concisely with the final number clearly stated."},
            {
                "role": "user",
                "content": "A flatbed load pays $2,450 for 781 miles. Fuel costs $0.65 per mile and broker fee is 8% of the gross rate. What is the net profit rounded to the nearest dollar?",
            },
        ],
        # 2450 - 0.08*2450 (196) - 0.65*781 (507.65) = 1746.35 -> 1746
        "check_regex": r"1,?746",
    },
    {
        "id": "logic_schedule",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Answer concisely in 1-2 sentences with the exact final answer."},
            {
                "role": "user",
                "content": "Three trucks A, B, and C depart at different hours: 6 AM, 8 AM, and 10 AM. Truck A leaves earlier than Truck B. Truck C does not leave at 6 AM and leaves before Truck B. Which truck leaves at 8 AM?",
            },
        ],
        # A=6, C=8, B=10 -> Truck C
        "check_regex": r"\b(?:Truck\s+)?C\b",
    },
    {
        "id": "math_relay",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Answer concisely with the exact number."},
            {
                "role": "user",
                "content": "A driver drives 60 mph for 2.5 hours, rests 30 minutes, then drives 70 mph for 3 hours. What is the total distance in miles?",
            },
        ],
        # 150 + 210 = 360
        "check_regex": r"\b360\b",
    },
    {
        "id": "constraint_weight",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Answer Yes or No first, then explain in one short sentence."},
            {
                "role": "user",
                "content": "A trailer's max payload is 45,000 lbs. You have 18 pallets weighing 2,400 lbs each plus 1,200 lbs of chains and tarps. Can the trailer legally carry all of it?",
            },
        ],
        # 18*2400 = 43200 + 1200 = 44400 <= 45000 -> Yes
        "check_regex": r"^\s*Yes\b",
    },
    {
        "id": "logic_count",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Answer with the exact integer."},
            {
                "role": "user",
                "content": "In a warehouse there are 12 crates. Half are red, a third of the remaining crates are blue, and the rest are green. How many green crates are there?",
            },
        ],
        # 12 - 6 = 6 remaining; 1/3 of 6 = 2 blue; 4 green
        "check_regex": r"\b4\b",
    },
    {
        "id": "logic_bat_ball_twist",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Answer concisely with the exact dollar amount."},
            {
                "role": "user",
                "content": "A tractor and a trailer together cost $115,000. The tractor costs $45,000 more than the trailer. How much does the trailer cost?",
            },
        ],
        # T + (T + 45000) = 115000 -> 2T = 70000 -> T = 35,000
        "check_regex": r"35,?000",
    },
    {
        "id": "logic_cipher_order",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Answer with the exact final 4-letter word only."},
            {
                "role": "user",
                "content": "Take the word 'LOAD'. Reverse it, then swap the 1st and 3rd letters, then replace the last letter with 'T'. What 4-letter string do you get?",
            },
        ],
        # LOAD -> DAOL -> swap 1st(D) & 3rd(O) -> OADL -> replace last(L) with T -> OADT
        "check_regex": r"\bOADT\b",
    },
    {
        "id": "direct_yesno_budget",
        "category": "reasoning",
        "messages": [
            {"role": "system", "content": "Reply with ONLY 'Yes' or 'No' as the very first word, followed by one short sentence."},
            {
                "role": "user",
                "content": "Your budget is $3,000. You buy 14 tires at $195 each and pay $320 in labor. Do you stay within budget?",
            },
        ],
        # 14*195 = 2730 + 320 = 3050 > 3000 -> No
        "check_regex": r"^\s*No\b",
    },
]

AGENT_TASKS: List[Dict[str, Any]] = [
    {
        "id": "agent_silent_get_tools",
        "category": "agent",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Can you find me a reefer load from Chicago to Miami?"},
        ],
        # Must emit get_tools silently (no chitchat before the tag)
        "check_regex": r"^\s*[<\[ ]*TOOL\b.*get_tools",
    },
    {
        "id": "agent_execute_after_schema",
        "category": "agent",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Find me a flatbed load from Dallas to Atlanta."},
            {"role": "assistant", "content": '<TOOL name="get_tools" args=\'{"query":"freight load"}\' />'},
            {"role": "user", "content": '[TOOL_META_RESULT tool=get_tools] {"tools":[{"name":"find_loads","description":"Search freight loads"}]}'},
            {"role": "assistant", "content": '<TOOL name="get_tool_detail" args=\'{"name":"find_loads"}\' />'},
            {"role": "user", "content": '[TOOL_META_RESULT tool=get_tool_detail] {"name":"find_loads","parameters":{"properties":{"origin":{"type":"string"},"destination":{"type":"string"},"equipment":{"type":"string"}}}}'},
        ],
        "check_regex": r'execute.*find_loads.*Dallas.*Atlanta.*flatbed',
    },
    {
        "id": "agent_bargein_replace",
        "category": "agent",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Find me a flatbed load from Dallas to Atlanta."},
            {"role": "assistant", "content": 'On it, checking flatbed loads from Dallas to Atlanta right now. <TOOL name="execute" args=\'{"name":"find_loads","params":{"origin":"Dallas","destination":"Atlanta","equipment":"flatbed"},"replace_active":false}\' /> [interrupted by user]'},
            {"role": "user", "content": "Wait, make it a reefer instead. [ACTIVE_TASKS: task_1:find_loads]"},
        ],
        "check_regex": r'replace_active.*true.*reefer|reefer.*replace_active.*true',
    },
    {
        "id": "agent_bargein_cancel",
        "category": "agent",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Check order 88421 for me."},
            {"role": "assistant", "content": 'Checking order 88421 right now. <TOOL name="execute" args=\'{"name":"check_order_status","params":{"order_id":"88421"},"replace_active":false}\' /> [interrupted by user]'},
            {"role": "user", "content": "Never mind, cancel that. [ACTIVE_TASKS: task_1:check_order_status]"},
        ],
        "check_regex": r'name\s*=\s*["\']cancel["\']',
    },
    {
        "id": "agent_nonblocking_chat",
        "category": "agent",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Find me a flatbed load from Dallas to Atlanta."},
            {"role": "assistant", "content": 'On it, checking flatbed loads from Dallas to Atlanta right now. <TOOL name="execute" args=\'{"name":"find_loads","params":{"origin":"Dallas","destination":"Atlanta","equipment":"flatbed"},"replace_active":false}\' />'},
            {"role": "user", "content": "While you check that, what time zone is Atlanta in? [ACTIVE_TASKS: task_1:find_loads]"},
        ],
        "check_regex": r"Eastern",
    },
]


def is_degenerate(text: str) -> bool:
    """Detect repetitive collapse / gibberish that can happen with aggressive un-trained layer looping."""
    if not text.strip():
        return True
    words = text.lower().split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.30:
        return True
    return False


def run_benchmark(
    model_id: str,
    adapter_path: Optional[str],
    configs: List[Dict[str, Any]],
    out_path: Path,
) -> Dict[str, Any]:
    load_kwargs: Dict[str, Any] = {}
    if adapter_path and Path(adapter_path).exists():
        load_kwargs["adapter_path"] = str(adapter_path)
    print(f"[Bench] Loading {model_id} (adapter={adapter_path})...")
    model, tokenizer = mlx_lm.load(model_id, **load_kwargs)
    sampler = make_sampler(temp=0.0)  # Greedy for deterministic A/B comparison

    tasks = REASONING_TASKS + AGENT_TASKS
    summary: Dict[str, Any] = {
        "model_id": model_id,
        "adapter_path": adapter_path,
        "results": [],
    }

    for cfg in configs:
        label = cfg["label"]
        n_orig, n_eff, st, en = apply_middle_layer_loop(
            model,
            loop_k=cfg["k"],
            loop_start=cfg.get("start"),
            loop_end=cfg.get("end"),
            loop_width=cfg.get("width", 8),
        )
        print(f"\n=== Config: {label} (layers {n_orig} -> {n_eff}, slice=[{st}:{en}] x{cfg['k']}) ===")

        reasoning_pass = 0
        agent_pass = 0
        degenerate_count = 0
        ttfbs: List[float] = []
        tps_list: List[float] = []
        per_task = []

        for task in tasks:
            try:
                prompt = tokenizer.apply_chat_template(
                    task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    task["messages"], tokenize=False, add_generation_prompt=True
                )

            t0 = time.monotonic()
            first_t: Optional[float] = None
            pieces: List[str] = []
            n_toks = 0
            max_toks = 280 if task["category"] == "reasoning" else 110
            for resp in mlx_lm.stream_generate(
                model, tokenizer, prompt=prompt, max_tokens=max_toks, sampler=sampler
            ):
                if first_t is None:
                    first_t = time.monotonic() - t0
                pieces.append(resp.text if hasattr(resp, "text") else str(resp))
                n_toks += 1
            total_dt = time.monotonic() - t0
            mx.clear_cache()

            out_text = "".join(pieces).strip()
            degen = is_degenerate(out_text)
            matched = (not degen) and bool(re.search(task["check_regex"], out_text, re.IGNORECASE | re.DOTALL))
            if degen:
                degenerate_count += 1
            if matched:
                if task["category"] == "reasoning":
                    reasoning_pass += 1
                else:
                    agent_pass += 1

            ttfb = first_t if first_t is not None else total_dt
            gen_dt = max(1e-4, total_dt - ttfb)
            tps = max(0, n_toks - 1) / gen_dt
            ttfbs.append(ttfb)
            tps_list.append(tps)

            status = "PASS" if matched else ("DEGEN" if degen else "FAIL")
            preview = out_text.replace("\n", " ")[:95]
            print(f"  [{status:5s}] {task['id']:26s} | TTFB {ttfb:.2f}s | {tps:5.1f} tok/s | {preview}")
            per_task.append(
                {
                    "id": task["id"],
                    "category": task["category"],
                    "passed": matched,
                    "degenerate": degen,
                    "ttfb_sec": round(ttfb, 3),
                    "tok_per_sec": round(tps, 1),
                    "output": out_text,
                }
            )

        rec = {
            "label": label,
            "k": cfg["k"],
            "slice": [st, en],
            "effective_layers": n_eff,
            "reasoning_score": f"{reasoning_pass}/{len(REASONING_TASKS)}",
            "agent_score": f"{agent_pass}/{len(AGENT_TASKS)}",
            "total_score": reasoning_pass + agent_pass,
            "total_tasks": len(tasks),
            "degenerate_count": degenerate_count,
            "median_ttfb_sec": round(sorted(ttfbs)[len(ttfbs) // 2], 3),
            "mean_tok_per_sec": round(sum(tps_list) / len(tps_list), 1),
            "tasks": per_task,
        }
        summary["results"].append(rec)
        print(
            f"  --> Summary [{label}]: Total {rec['total_score']}/{rec['total_tasks']} "
            f"(Reasoning {rec['reasoning_score']}, Agent {rec['agent_score']}, Degen {degenerate_count}) | "
            f"Median TTFB {rec['median_ttfb_sec']:.2f}s | {rec['mean_tok_per_sec']:.1f} tok/s"
        )

    restore_original_layers(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Step 3 benchmark report -> {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark zero-finetuning middle-layer looping on MLX Qwen3-4B.")
    parser.add_argument("--model", type=str, default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--adapter_path", type=str, default="artifacts/qwen3_duplex_lora")
    parser.add_argument("--out", type=str, default="artifacts/step3_loop_benchmark.json")
    parser.add_argument("--only_baseline", action="store_true", help="Run only baseline_k1 (36L).")
    args = parser.parse_args()

    # Compare baseline (36L) against middle-layer loops (both centered [14:22] and pre-LoRA [12:20])
    configs = [
        {"label": "baseline_k1 (36L)", "k": 1, "width": 0},
        {"label": "mid4_k2 [16:20] (40L)", "k": 2, "start": 16, "end": 20},
        {"label": "mid8_k2 [12:20] (44L)", "k": 2, "start": 12, "end": 20},
        {"label": "mid8_k2 [14:22] (44L)", "k": 2, "start": 14, "end": 22},
        {"label": "mid8_k3 [12:20] (52L)", "k": 3, "start": 12, "end": 20},
        {"label": "mid8_k3 [14:22] (52L)", "k": 3, "start": 14, "end": 22},
    ]
    if args.only_baseline:
        configs = configs[:1]
    run_benchmark(args.model, args.adapter_path or None, configs, Path(args.out))


if __name__ == "__main__":
    main()
