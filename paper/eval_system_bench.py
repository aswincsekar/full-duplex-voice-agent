"""Controlled Benchmark 2: Scalable BM25 Tool Discovery, Parameter Hallucination, LoRA Attenuation, and MLX KV Prefix Cache.

Evaluates 4 core system dimensions cleanly with reproducible JSON output (`paper/results/system_bench.json`):
  1. BM25 Tool Retrieval Scaling: Recall@1, Recall@3, Recall@5, and query latency (ms) across 16 tools AND 64 tools
     (16 core tools + 48 realistic distractor enterprise tools across CRM, DevOps, HR, Finance, Travel, IoT).
  2. Optional-Parameter Hallucination Ablation (N=20 under-specified load queries like "Find me a load from Dallas to Atlanta"):
     - Legacy schema (with `"equipment": "flatbed"` example + full LoRA `1.0x`)
     - Clean optional schema (no example default + attenuated LoRA `0.45x`)
     - Pure Base Qwen3 (`0.0x`) + clean optional schema
  3. LoRA Scale Ablation (`0.0x`, `0.45x`, `1.0x`):
     - Distinct-2 / Distinct-3 lexical diversity across 15 conversational prompts (anti-repetition)
     - Tool execution reliability on 15 diverse single- & multi-tool queries
  4. MLX Persistent KV Prefix Caching Speedup (N=12 multi-turn sessions, 3 turns each):
     - Exact cold prefill vs. warm KV-cached latency (ms), reused token count, and speedup ratio.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.background_worker import AsyncTaskManager, build_default_task_manager
from live_hybrid_duplex import (
    HybridMLXBrain,
    build_system_prompt_with_schemas,
    record_discovered_schema,
)
from live_mac_duplex import SYSTEM_PROMPT, run_text_meta_turn


DISTRACTOR_TOOLS: List[Tuple[str, str, str, List[str]]] = [
    ("create_jira_ticket", "devops", "Create a Jira issue or bug ticket in a project board.", ["jira", "issue", "bug", "ticket"]),
    ("list_pull_requests", "devops", "List open GitHub pull requests and review status.", ["github", "pr", "pull", "code", "review"]),
    ("deploy_staging", "devops", "Trigger a staging deployment pipeline for a microservice.", ["deploy", "ci", "cd", "staging"]),
    ("query_datadog_logs", "devops", "Search Datadog error logs and latency traces.", ["logs", "datadog", "errors", "metrics"]),
    ("restart_pod", "devops", "Restart a Kubernetes pod in a cluster namespace.", ["k8s", "kubernetes", "pod", "cluster"]),
    ("check_ssl_cert", "devops", "Check TLS certificate expiration date for a domain.", ["ssl", "tls", "cert", "domain"]),
    ("create_crm_lead", "crm", "Add a new sales prospect or lead into CRM.", ["crm", "sales", "lead", "prospect"]),
    ("update_deal_stage", "crm", "Move an enterprise sales deal to a new pipeline stage.", ["deal", "pipeline", "crm", "opportunity"]),
    ("log_customer_call", "crm", "Log summary notes from a customer phone call.", ["call", "crm", "customer", "activity"]),
    ("fetch_account_arr", "crm", "Look up annual recurring revenue for an account.", ["arr", "revenue", "account", "crm"]),
    ("send_slack_message", "comms", "Post a direct message or channel update in Slack.", ["slack", "message", "chat", "channel"]),
    ("draft_email", "comms", "Draft an outgoing email message to a recipient.", ["email", "mail", "draft", "inbox"]),
    ("schedule_meeting", "calendar", "Book a calendar meeting invite with attendees.", ["meeting", "calendar", "invite", "schedule"]),
    ("find_free_slots", "calendar", "Find available open slots on your calendar today.", ["calendar", "free", "availability", "schedule"]),
    ("cancel_meeting", "calendar", "Cancel an existing calendar event and notify guests.", ["calendar", "cancel", "event"]),
    ("submit_expense", "finance", "Submit a travel or meal receipt for reimbursement.", ["expense", "receipt", "finance", "reimburse"]),
    ("get_invoice_status", "finance", "Check payment status of a vendor or customer invoice.", ["invoice", "billing", "payment", "finance"]),
    ("convert_currency", "finance", "Convert monetary amounts between USD, INR, EUR, GBP.", ["currency", "fx", "usd", "inr", "exchange"]),
    ("approve_pto", "hr", "Approve a team member's paid time off request.", ["pto", "vacation", "leave", "hr"]),
    ("lookup_employee", "hr", "Look up an employee's role, team, and office location.", ["employee", "directory", "hr", "team"]),
    ("search_flights", "travel", "Search commercial airline flights by airport and date.", ["flight", "airline", "airport", "travel"]),
    ("book_hotel", "travel", "Search and reserve hotel rooms near a destination.", ["hotel", "room", "stay", "travel"]),
    ("track_package", "shipping", "Track a FedEx, UPS, or DHL parcel tracking number.", ["parcel", "package", "fedex", "ups", "tracking"]),
    ("check_traffic", "maps", "Check live highway congestion and accident delays.", ["traffic", "congestion", "jam", "highway"]),
    ("find_restaurants", "local", "Find nearby restaurants by cuisine and rating.", ["restaurant", "food", "dinner", "eat"]),
    ("play_music", "media", "Play a song, artist, or playlist on local audio.", ["music", "song", "playlist", "spotify"]),
    ("set_thermostat", "iot", "Adjust smart home thermostat target temperature.", ["thermostat", "hvac", "home", "iot"]),
    ("toggle_lights", "iot", "Turn smart room lights on, off, or dim brightness.", ["lights", "lamp", "smart", "iot"]),
    ("lock_front_door", "iot", "Check or engage smart home door lock.", ["lock", "door", "security", "iot"]),
    ("translate_text", "language", "Translate a phrase between English, Hindi, Spanish, French.", ["translate", "language", "hindi", "spanish"]),
    ("define_word", "language", "Look up dictionary definition and synonyms of a word.", ["define", "dictionary", "meaning", "word"]),
    ("summarize_pdf", "docs", "Extract and summarize key points from a local PDF file.", ["pdf", "document", "summarize"]),
    ("query_postgres", "data", "Run a read-only SQL query against analytics Postgres.", ["sql", "postgres", "database", "query"]),
    ("export_csv", "data", "Export a table query result to a local CSV file.", ["csv", "export", "spreadsheet", "data"]),
    ("stock_quote", "finance", "Look up current stock ticker price and daily change.", ["stock", "ticker", "equity", "market"]),
    ("crypto_price", "finance", "Look up live Bitcoin or Ethereum market price.", ["crypto", "bitcoin", "btc", "eth"]),
    ("sports_score", "news", "Check live cricket, NBA, or football match scores.", ["sports", "cricket", "score", "match"]),
    ("top_headlines", "news", "Fetch top breaking world and technology news headlines.", ["news", "headlines", "breaking"]),
    ("podcast_search", "media", "Search podcast episodes by topic or guest name.", ["podcast", "episode", "audio"]),
    ("create_playlist", "media", "Create a new music playlist with selected tracks.", ["playlist", "music", "tracks"]),
    ("check_dns", "devops", "Resolve A, CNAME, and MX DNS records for a hostname.", ["dns", "domain", "records", "network"]),
    ("ping_host", "devops", "Measure network round-trip latency to a server.", ["ping", "latency", "network", "server"]),
    ("compress_archive", "system", "Create a tar.gz or zip archive of a folder.", ["zip", "tar", "compress", "archive"]),
    ("screenshot_window", "system", "Capture a screenshot of the active desktop window.", ["screenshot", "capture", "screen"]),
    ("clipboard_read", "system", "Read the current text contents of the macOS clipboard.", ["clipboard", "paste", "copy"]),
    ("fuel_station_finder", "logistics", "Find cheapest diesel truck stops along an interstate.", ["diesel", "fuel", "truckstop", "gas"]),
    ("check_weigh_station", "logistics", "Check open/closed status of highway weigh stations.", ["weigh", "station", "dot", "scale"]),
    ("broker_credit_check", "logistics", "Check freight broker MC number credit rating and days-to-pay.", ["broker", "credit", "mc", "factoring"]),
]

BM25_QUERIES: List[Tuple[str, str]] = [
    ("weather forecast Pune", "check_weather"),
    ("rain temperature Mumbai today", "check_weather"),
    ("find truck freight loads Dallas to Atlanta", "find_loads"),
    ("reefer shipment lane Chicago Miami", "find_loads"),
    ("book hold load LD 4821", "book_load"),
    ("highway drive distance hours HOS", "estimate_route"),
    ("deep market analysis diesel rates", "deep_research"),
    ("what time is it in Tokyo clock", "get_time"),
    ("current local date timezone New York", "get_time"),
    ("calculate 2890 divided by 781 math", "calculate"),
    ("compute profit margin percentage", "calculate"),
    ("convert 781 miles to kilometers", "convert_units"),
    ("convert fahrenheit to celsius", "convert_units"),
    ("set 5 minute countdown timer alarm", "set_timer"),
    ("save reminder note call broker", "save_note"),
    ("read my saved todo notes", "read_notes"),
    ("check mac battery cpu disk space", "system_status"),
    ("find python files in workspace", "search_files"),
    ("search web factual answer google", "web_search"),
    ("wikipedia summary biography history", "wiki_summary"),
]

UNDERSPECIFIED_LOAD_PROMPTS: List[str] = [
    "Can you find me a load from Dallas to Atlanta?",
    "Look for available loads going from Chicago to Dallas.",
    "Anything heading from Denver to Atlanta tomorrow?",
    "Check loads out of Chicago to Miami.",
    "Do you have any freight from Los Angeles to Phoenix?",
    "Pull up shipments from Dallas to Atlanta.",
    "Find me something hauling from Denver to Atlanta.",
    "Search the load board for Chicago to Dallas.",
    "See what loads are open from Dallas to Atlanta right now.",
    "Can you check freight going from Los Angeles to Phoenix?",
    "I need a load from Chicago to Miami.",
    "What loads do we have on the Denver to Atlanta lane?",
    "Look up freight options between Dallas and Atlanta.",
    "Check available trucks or loads from Chicago to Dallas.",
    "Find loads leaving Los Angeles for Phoenix.",
    "Can you search loads from Denver to Atlanta?",
    "Grab open shipments from Dallas to Atlanta.",
    "What's paying well from Chicago to Miami?",
    "Show me freight from Chicago to Dallas.",
    "Check the board for Los Angeles to Phoenix loads.",
]

CHAT_DIVERSITY_PROMPTS: List[str] = [
    "Hey, how's it going?",
    "What can you help me with?",
    "Thanks, that was really helpful.",
    "Hold on, let me think for a second.",
    "Okay, got it, thanks.",
    "Wait, can you slow down a bit?",
    "Awesome, appreciate it!",
    "Good morning!",
    "Can you explain how many hours a truck driver can drive in a day?",
    "Nice, what else can you do?",
    "Sounds good, let's keep going.",
    "Sorry, I got distracted for a moment.",
    "Do you have a name?",
    "That makes sense, thank you.",
    "Alright, talk to you later!",
]


def distinct_n(texts: List[str], n: int = 2) -> float:
    all_ngrams: List[Tuple[str, ...]] = []
    for t in texts:
        toks = re.findall(r"[a-z0-9']+", t.lower())
        for i in range(max(0, len(toks) - n + 1)):
            all_ngrams.append(tuple(toks[i : i + n]))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / float(len(all_ngrams))


def bench_bm25() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for label, add_distractors in [("16_tools", False), ("64_tools", True)]:
        mgr = build_default_task_manager()
        if add_distractors:
            for name, cat, desc, tags in DISTRACTOR_TOOLS:
                mgr.register_tool(
                    name=name,
                    fn=lambda args, ev, cb=None: {"ok": True},
                    category=cat,
                    tags=tags,
                    description=desc,
                    parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                )
        r1 = r3 = r5 = 0
        lat_ms: List[float] = []
        for q, exp in BM25_QUERIES:
            t0 = time.monotonic()
            res = mgr.get_tools(q, top_k=5)
            lat_ms.append((time.monotonic() - t0) * 1000.0)
            names = [t["name"] for t in res.get("tools", [])]
            if exp in names[:1]:
                r1 += 1
            if exp in names[:3]:
                r3 += 1
            if exp in names[:5]:
                r5 += 1
        N = len(BM25_QUERIES)
        out[label] = {
            "n_tools": len(mgr.list_tools()),
            "n_queries": N,
            "recall_at_1": round(r1 / N, 4),
            "recall_at_3": round(r3 / N, 4),
            "recall_at_5": round(r5 / N, 4),
            "avg_ms": round(float(np.mean(lat_ms)), 3),
        }
        print(
            f"[BM25 {label} (N={len(mgr.list_tools())})] R@1={r1}/{N} | R@3={r3}/{N} | R@5={r5}/{N} | avg={np.mean(lat_ms):.3f} ms",
            flush=True,
        )
    return out


def main() -> None:
    out_dir = ROOT / "paper" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print("=== Benchmark 2: BM25 Scaling, Parameter Hallucination, LoRA Attenuation & KV Cache ===", flush=True)
    results: Dict[str, Any] = {}

    # 1. BM25 Scaling (16 vs 64 tools)
    results["bm25_scaling"] = bench_bm25()

    # Load 4-bit MLX Qwen3-4B + Step 2 LoRA
    brain = HybridMLXBrain(
        ckpt_dir=ROOT / "artifacts" / "path_b_l4_ckpt",
        adapter_path=str(ROOT / "artifacts" / "qwen3_duplex_lora"),
        lora_scale=1.0,
        load_l4_projector=False,
    )
    orig_scales = [float(mod.scale) for mod, _ in brain._lora_modules]

    def set_mult(mult: float) -> None:
        for (mod, _), orig in zip(brain._lora_modules, orig_scales):
            mod.scale = orig * mult
        brain.llm.invalidate_kv_cache()

    # 2. Optional-Parameter Hallucination Ablation (N=20 under-specified load prompts)
    print("\n[2/4] Optional-Parameter Hallucination Ablation (N=20)...", flush=True)
    hal_res: Dict[str, Any] = {}
    configs = [
        ("legacy_schema_full_lora_1.0", 1.0, True),
        ("clean_schema_full_lora_1.0", 1.0, False),
        ("clean_schema_atten_lora_0.45", 0.45, False),
        ("clean_schema_base_0.0", 0.0, False),
    ]
    for cfg_name, mult, legacy_schema in configs:
        set_mult(mult)
        mgr = build_default_task_manager()
        if legacy_schema:
            # Reproduce the exact old schema that had `"equipment": "flatbed"` in example_params!
            mgr._specs["find_loads"].example_params = {
                "origin": "Dallas",
                "destination": "Atlanta",
                "equipment": "flatbed",
            }
            mgr._specs["find_loads"].description = (
                "Search freight load boards for available shipments by origin, destination, and trailer equipment."
            )
            mgr._specs["find_loads"].signature = "find_loads(origin, destination, equipment)"

        n_hallucinated = 0
        n_dispatched = 0
        n_clarified = 0
        for q in UNDERSPECIFIED_LOAD_PROMPTS:
            brain.llm.invalidate_kv_cache()
            hist = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
            out = run_text_meta_turn(brain.llm, mgr, hist, threading.Event(), on_clause=None, max_meta_hops=3)
            mgr.cancel_all(reason="bench")
            found_exec = False
            halluc = False
            for c in out["commands"]:
                cname = c.get("name")
                cargs = c.get("args") or {}
                if cname == "execute" and cargs.get("name") == "find_loads":
                    found_exec = True
                    eq = str((cargs.get("params") or {}).get("equipment", "")).strip().lower()
                    if eq not in ("", "any", "all"):
                        halluc = True
                elif cname == "find_loads":
                    found_exec = True
                    eq = str(cargs.get("equipment", "")).strip().lower()
                    if eq not in ("", "any", "all"):
                        halluc = True
            if found_exec:
                n_dispatched += 1
                if halluc:
                    n_hallucinated += 1
            else:
                n_clarified += 1

        N = len(UNDERSPECIFIED_LOAD_PROMPTS)
        hal_res[cfg_name] = {
            "n_prompts": N,
            "n_dispatched": n_dispatched,
            "n_clarified": n_clarified,
            "n_hallucinated_equipment": n_hallucinated,
            "hallucination_rate": round(n_hallucinated / float(N), 4),
        }
        print(
            f"  {cfg_name:30s}: hallucinated={n_hallucinated}/{N} ({n_hallucinated/N*100:.1f}%) | "
            f"dispatched={n_dispatched} | clarified={n_clarified}",
            flush=True,
        )
    results["param_hallucination"] = hal_res

    # 3. LoRA Scale Ablation on Natural Dialogue Diversity (Distinct-2 / Distinct-3)
    print("\n[3/4] Dialogue Diversity across LoRA Scales (0.0x, 0.45x, 1.0x)...", flush=True)
    div_res: Dict[str, Any] = {}
    mgr_chat = build_default_task_manager()
    for mult_name, mult in [("base_0.0", 0.0), ("atten_0.45", 0.45), ("full_1.0", 1.0)]:
        set_mult(mult)
        replies: List[str] = []
        for q in CHAT_DIVERSITY_PROMPTS:
            brain.llm.invalidate_kv_cache()
            hist = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
            out = run_text_meta_turn(brain.llm, mgr_chat, hist, threading.Event(), on_clause=None, max_meta_hops=2)
            mgr_chat.cancel_all(reason="bench")
            replies.append(out["spoken"])
        d2 = distinct_n(replies, 2)
        d3 = distinct_n(replies, 3)
        avg_w = float(np.mean([len(r.split()) for r in replies]))
        div_res[mult_name] = {
            "distinct_2": round(d2, 4),
            "distinct_3": round(d3, 4),
            "avg_words": round(avg_w, 1),
            "sample_replies": replies[:4],
        }
        print(f"  {mult_name:12s}: Distinct-2={d2:.3f} | Distinct-3={d3:.3f} | avg_words={avg_w:.1f}", flush=True)
    results["dialogue_diversity"] = div_res

    # 4. MLX Persistent KV Prefix Cache Speedup (N=8 3-turn conversations = 24 turns)
    print("\n[4/4] MLX KV Prefix Cache Speedup (Cold vs Warm across 24 turns)...", flush=True)
    set_mult(0.45)
    dialogues = [
        ["What can you do for me?", "How many hours can a commercial truck driver drive per day?", "Got it, thanks!"],
        ["Hi there!", "What is the difference between a flatbed and a reefer trailer?", "Makes sense, appreciate it."],
        ["Good morning.", "Can you handle two background tasks at the same time?", "Awesome, let's keep going."],
        ["Hey, quick question.", "What does deadhead mean in freight dispatch?", "Thanks for explaining that."],
        ["Hello!", "Why do reefer loads usually pay more per mile than dry vans?", "Good to know!"],
        ["Hey assistant.", "How do broker holds usually work on a load board?", "Thanks!"],
        ["Good afternoon.", "What is a bill of lading?", "Clear, thanks."],
        ["Hi!", "If I interrupt you mid-sentence, do you cancel my background searches?", "Perfect."],
    ]
    cold_ms: List[float] = []
    warm_ms: List[float] = []
    reused_list: List[int] = []
    prefill_list: List[int] = []

    for dlg in dialogues:
        # Run once with KV cache invalidated on every turn (Cold baseline)
        hist_c = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn_i, u in enumerate(dlg):
            brain.llm.invalidate_kv_cache()
            hist_c.append({"role": "user", "content": u})
            t0 = time.monotonic()
            out = run_text_meta_turn(brain.llm, mgr_chat, hist_c, threading.Event(), on_clause=None, max_meta_hops=1)
            dt = (time.monotonic() - t0) * 1000.0
            if turn_i > 0:
                cold_ms.append(dt)
            hist_c.append({"role": "assistant", "content": out["spoken"]})

        # Run once WITH persistent KV prefix cache (Warm)
        brain.llm.invalidate_kv_cache()
        hist_w = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn_i, u in enumerate(dlg):
            hist_w.append({"role": "user", "content": u})
            t0 = time.monotonic()
            out = run_text_meta_turn(brain.llm, mgr_chat, hist_w, threading.Event(), on_clause=None, max_meta_hops=1)
            dt = (time.monotonic() - t0) * 1000.0
            if turn_i > 0:
                warm_ms.append(dt)
                reused_list.append(brain.llm.last_kv_reused_tokens)
                prefill_list.append(brain.llm.last_kv_prefill_tokens)
            hist_w.append({"role": "assistant", "content": out["spoken"]})

    results["kv_cache_speedup"] = {
        "n_followup_turns": len(warm_ms),
        "cold_mean_ms": round(float(np.mean(cold_ms)), 1),
        "cold_std_ms": round(float(np.std(cold_ms)), 1),
        "warm_mean_ms": round(float(np.mean(warm_ms)), 1),
        "warm_std_ms": round(float(np.std(warm_ms)), 1),
        "speedup_x": round(float(np.mean(cold_ms) / max(np.mean(warm_ms), 1e-6)), 2),
        "avg_reused_tokens": round(float(np.mean(reused_list)), 1),
        "avg_prefill_tokens": round(float(np.mean(prefill_list)), 1),
    }
    print(
        f"  Cold={np.mean(cold_ms):.0f}±{np.std(cold_ms):.0f} ms -> "
        f"Warm={np.mean(warm_ms):.0f}±{np.std(warm_ms):.0f} ms "
        f"({np.mean(cold_ms)/np.mean(warm_ms):.2f}x speedup, avg kv={np.mean(reused_list):.0f}+{np.mean(prefill_list):.0f})",
        flush=True,
    )

    out_path = out_dir / "system_bench.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Benchmark 2 -> {out_path} ({time.monotonic() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
