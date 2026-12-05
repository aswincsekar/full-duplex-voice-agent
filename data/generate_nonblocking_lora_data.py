"""Generate diverse, de-overfitted multi-turn JSONL data for Step 2 MLX LoRA fine-tuning of Qwen3-4B.

Teaches the text LLM to:
  1. Stay completely SILENT during instant metadata hops (`get_tools` & `get_tool_detail`)
  2. Emit varied, natural spoken hold acknowledgments + `<TOOL name="execute" .../>`
  3. Keep chatting naturally while long-running background tasks run (`[ACTIVE_TASKS: ... | 24s | stage 2 of 3]`)
     and report real progress when asked
  4. Run MULTIPLE background tasks in parallel (`replace_active: false`), summarize coalesced multi-results,
     pivot one tool (`replace_active: true`), or selectively cancel one task (`cancel(task_id="task_2")`)
  5. Maintain varied, natural small talk (zero repetitive canned lines, zero emojis/markdown)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any, Dict, List

from live_mac_duplex import SYSTEM_PROMPT

DOMAINS: List[Dict[str, Any]] = [
    {
        "query_kw": "freight load",
        "tool": "find_loads",
        "desc": "Search freight load boards for available shipments by origin, destination, and trailer equipment.",
        "schema": {
            "name": "find_loads",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "equipment": {"type": "string", "enum": ["flatbed", "reefer", "dry van"]},
                },
            },
        },
        "cases": [
            (
                "Hey, can you find me a flatbed load from Dallas to Atlanta?",
                {"origin": "Dallas", "destination": "Atlanta", "equipment": "flatbed"},
                "Sure thing, pulling up flatbed loads from Dallas to Atlanta.",
                {"count": 1, "loads": [{"load_id": "LD-4821", "origin": "Dallas, TX", "destination": "Atlanta, GA", "equipment": "flatbed", "rate": "$2,450", "miles": "781 miles", "weight": "42,000 lbs", "pickup": "tomorrow at 8 AM", "broker": "LoneStar Freight"}]},
                "LoneStar Freight has a flatbed from Dallas to Atlanta paying 2,450 dollars for 781 miles, picking up tomorrow at 8 AM. Want me to put a hold on it?",
                "Wait, actually make it a reefer instead.",
                {"origin": "Dallas", "destination": "Atlanta", "equipment": "reefer"},
                "Switching that over to reefer loads from Dallas to Atlanta.",
                {"count": 1, "loads": [{"load_id": "LD-4829", "origin": "Dallas, TX", "destination": "Atlanta, GA", "equipment": "reefer", "rate": "$2,890", "miles": "781 miles", "weight": "38,500 lbs", "pickup": "tomorrow at 6 AM", "broker": "ColdChain Express"}]},
                "ColdChain Express has a reefer from Dallas to Atlanta for 2,890 dollars tomorrow at 6 AM. Should I reserve that one?",
            ),
            (
                "Look for dry van loads going from Chicago to Dallas.",
                {"origin": "Chicago", "destination": "Dallas", "equipment": "dry van"},
                "Let me search dry van loads out of Chicago to Dallas.",
                {"count": 1, "loads": [{"load_id": "LD-5102", "origin": "Chicago, IL", "destination": "Dallas, TX", "equipment": "dry van", "rate": "$2,600", "miles": "925 miles", "weight": "43,000 lbs", "pickup": "tomorrow at 9 AM", "broker": "Midwest Direct"}]},
                "Midwest Direct has a dry van load from Chicago to Dallas for 2,600 dollars, picking up tomorrow at 9 AM. Would you like to book it?",
                "Actually change the destination to Miami with a reefer.",
                {"origin": "Chicago", "destination": "Miami", "equipment": "reefer"},
                "Updating that search to reefer loads from Chicago to Miami.",
                {"count": 1, "loads": [{"load_id": "LD-5118", "origin": "Chicago, IL", "destination": "Miami, FL", "equipment": "reefer", "rate": "$3,950", "miles": "1,380 miles", "weight": "39,000 lbs", "pickup": "tomorrow at 7 AM", "broker": "FreshLine Freight"}]},
                "FreshLine Freight has a reefer from Chicago to Miami paying 3,950 dollars for 1,380 miles tomorrow at 7 AM. Want me to hold it?",
            ),
            (
                "Can you check flatbed loads from Denver to Atlanta?",
                {"origin": "Denver", "destination": "Atlanta", "equipment": "flatbed"},
                "Starting a search for Denver to Atlanta flatbeds now.",
                {"count": 1, "loads": [{"load_id": "LD-5310", "origin": "Denver, CO", "destination": "Atlanta, GA", "equipment": "flatbed", "rate": "$3,350", "miles": "1,402 miles", "weight": "41,000 lbs", "pickup": "tomorrow at 7 AM", "broker": "Rocky Mountain Haul"}]},
                "Rocky Mountain Haul has a flatbed from Denver to Atlanta for 3,350 dollars over 1,402 miles tomorrow at 7 AM. Want to grab it?",
                "Sorry, make that a reefer from Denver to Atlanta.",
                {"origin": "Denver", "destination": "Atlanta", "equipment": "reefer"},
                "No problem, checking Denver to Atlanta reefers instead.",
                {"count": 1, "loads": [{"load_id": "LD-5314", "origin": "Denver, CO", "destination": "Atlanta, GA", "equipment": "reefer", "rate": "$3,820", "miles": "1,402 miles", "weight": "39,500 lbs", "pickup": "tomorrow at 6 AM", "broker": "FrontRange Cold"}]},
                "FrontRange Cold has a reefer from Denver to Atlanta paying 3,820 dollars for 1,402 miles tomorrow at 6 AM. Want me to put a hold on it?",
            ),
            (
                "See if there are any flatbeds from Los Angeles to Phoenix.",
                {"origin": "Los Angeles", "destination": "Phoenix", "equipment": "flatbed"},
                "I'll check LA to Phoenix flatbed openings for you.",
                {"count": 1, "loads": [{"load_id": "LD-5204", "origin": "Los Angeles, CA", "destination": "Phoenix, AZ", "equipment": "flatbed", "rate": "$1,450", "miles": "373 miles", "weight": "44,000 lbs", "pickup": "today at 4 PM", "broker": "Desert Haul Co"}]},
                "Desert Haul Co has a flatbed from Los Angeles to Phoenix for 1,450 dollars, picking up today at 4 PM. Should I hold it?",
                "Hold on, check dry van loads on that lane instead.",
                {"origin": "Los Angeles", "destination": "Phoenix", "equipment": "dry van"},
                "Alright, looking at LA to Phoenix dry vans instead.",
                {"count": 1, "loads": [{"load_id": "LD-5210", "origin": "Los Angeles, CA", "destination": "Phoenix, AZ", "equipment": "dry van", "rate": "$1,280", "miles": "373 miles", "weight": "40,000 lbs", "pickup": "tomorrow at 10 AM", "broker": "Southwest Van"}]},
                "Southwest Van has a dry van from Los Angeles to Phoenix for 1,280 dollars tomorrow at 10 AM. Want to book it?",
            ),
        ],
    },
    {
        "query_kw": "book hold load",
        "tool": "book_load",
        "desc": "Place a 15-minute broker hold or booking confirmation on a specific freight load ID.",
        "schema": {
            "name": "book_load",
            "parameters": {"type": "object", "properties": {"load_id": {"type": "string"}}, "required": ["load_id"]},
        },
        "cases": [
            (
                "Go ahead and hold load LD-4821 for me.",
                {"load_id": "LD-4821"},
                "Calling the broker desk to hold load LD-4821.",
                {"load_id": "LD-4821", "status": "hold_confirmed", "hold_expires_minutes": 15, "confirmation_code": "CONF-4821"},
                "All set, load LD-4821 is held for 15 minutes with confirmation code CONF-4821.",
                "Wait, hold LD-4829 instead!",
                {"load_id": "LD-4829"},
                "Switching that hold over to LD-4829.",
                {"load_id": "LD-4829", "status": "hold_confirmed", "hold_expires_minutes": 15, "confirmation_code": "CONF-4829"},
                "Done, LD-4829 is now held for 15 minutes under confirmation code CONF-4829.",
            ),
        ],
    },
    {
        "query_kw": "weather route forecast",
        "tool": "check_weather",
        "desc": "Check current weather and road forecast along a highway route or city.",
        "schema": {
            "name": "check_weather",
            "parameters": {"type": "object", "properties": {"route": {"type": "string"}}, "required": ["route"]},
        },
        "cases": [
            (
                "Can you check the weather along I-70 from Denver to Atlanta?",
                {"route": "I-70 Denver to Atlanta"},
                "Pulling up the weather forecast along I-70.",
                {"location": "I-70 Denver to Atlanta", "forecast": "Clear and crisp around Denver at 48 degrees, light crosswinds through Kansas, and dry roads into Atlanta."},
                "It's clear around Denver at 48 degrees with light crosswinds in Kansas and dry roads into Atlanta.",
                "Wait, check I-20 from Dallas to Atlanta instead.",
                {"route": "I-20 Dallas to Atlanta"},
                "Switching the weather check to I-20 from Dallas to Atlanta.",
                {"location": "I-20 Dallas to Atlanta", "forecast": "Clear skies from Dallas through Louisiana around 66 degrees, with scattered light rain near Birmingham tomorrow morning."},
                "I-20 looks clear through Texas and Louisiana around 66 degrees, with light rain near Birmingham tomorrow morning.",
            ),
        ],
    },
    {
        "query_kw": "deep research market analysis",
        "tool": "deep_research",
        "desc": "Run a longer multi-stage (~14s) deep market rate, diesel cost, and lane analysis in the background.",
        "schema": {
            "name": "deep_research",
            "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
        },
        "cases": [
            (
                "Run a deep market rate analysis for Denver to Atlanta reefers.",
                {"topic": "Denver to Atlanta reefer market rates"},
                "Kickstarting that deep market analysis for Denver to Atlanta reefers. It takes about fifteen seconds, so feel free to keep chatting.",
                {"topic": "Denver to Atlanta reefer market rates", "summary": "Spot rates are up 6 percent week over week, reefer lanes average $2.75 per mile, and morning pickups under 40,000 pounds are booking fastest."},
                "Your deep market analysis is in: Denver to Atlanta reefer spot rates are up 6 percent this week, averaging 2.75 dollars per mile, with morning pickups moving fastest. Want me to pull live loads on that lane?",
                "Actually run the deep analysis on Chicago to Miami instead.",
                {"topic": "Chicago to Miami reefer market rates"},
                "Switching the deep analysis over to Chicago to Miami reefers.",
                {"topic": "Chicago to Miami reefer market rates", "summary": "Chicago to Miami reefer rates are up 4 percent this week, averaging $2.85 per mile with tight capacity heading into the weekend."},
                "The Chicago to Miami analysis is ready: reefer rates are up 4 percent this week at 2.85 dollars per mile, and capacity is tightening for the weekend.",
            ),
        ],
    },
    {
        "query_kw": "order status tracking",
        "tool": "check_order_status",
        "desc": "Look up shipping and delivery status for an order ID.",
        "schema": {
            "name": "check_order_status",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
        },
        "cases": [
            (
                "Can you check the status of my order 88421?",
                {"order_id": "88421"},
                "Looking up order 88421 now.",
                {"order_id": "88421", "status": "out_for_delivery", "eta": "today by 5 PM"},
                "Order 88421 is out for delivery and scheduled to arrive today by 5 PM.",
                "Sorry, I meant order 88499.",
                {"order_id": "88499"},
                "Checking order 88499 instead.",
                {"order_id": "88499", "status": "in_transit", "eta": "Friday afternoon"},
                "Order 88499 is in transit and expected Friday afternoon.",
            ),
        ],
    },
]

# Non-blocking mid-search side questions (varied, natural, with real progress awareness!)
SIDE_CHATS = [
    (
        "While you check that, how many hours can a truck driver legally drive in a day?",
        "Federal rules allow up to eleven hours of driving within a fourteen-hour workday after ten hours off. Your search is still running in the background.",
    ),
    (
        "By the way, what time zone is Atlanta in?",
        "Atlanta is on Eastern Time, an hour ahead of Central and two hours ahead of Mountain. I'll share the results as soon as they finish.",
    ),
    (
        "Quick question, roughly how far can a driver cover in a full day?",
        "Most highway drivers cover about five hundred to six hundred fifty miles a day depending on traffic and weather.",
    ),
    (
        "How long does a broker hold usually last?",
        "Usually about fifteen minutes, just long enough to confirm with your driver or dispatch.",
    ),
    (
        "What's twenty percent of four thousand dollars?",
        "Twenty percent of four thousand dollars is eight hundred dollars.",
    ),
    (
        "How many miles is it roughly from Denver to Atlanta?",
        "Denver to Atlanta is roughly fourteen hundred miles along I-70 and I-24.",
    ),
]

# Long-running task progress check dialogues (reads live elapsed time & stage from [ACTIVE_TASKS: ...])
PROGRESS_CHATS = [
    (
        "How is that deep analysis coming along? [ACTIVE_TASKS: task_1:deep_research(topic=Denver to Atlanta reefer market rates | 6s | stage 2 of 3: comparing diesel prices and broker margins)]",
        "It's six seconds in and on stage two of three right now, comparing diesel prices and broker margins. Should wrap up in just a few more seconds.",
    ),
    (
        "Is that report done yet? [ACTIVE_TASKS: task_1:deep_research(topic=Denver to Atlanta reefer market rates | 11s | stage 3 of 3: finalizing summary)]",
        "Almost there, it's eleven seconds in and on the final stage putting the summary together.",
    ),
    (
        "What's running right now? [ACTIVE_TASKS: task_1:deep_research(topic=Denver to Atlanta reefer market rates | 8s | stage 2 of 3: comparing diesel prices); task_2:check_weather(route=I-70 | 2s | fetching forecast for I-70)]",
        "Right now I have two things running in parallel: your Denver to Atlanta deep market analysis is on stage two of three, and the I-70 weather forecast is just pulling in.",
    ),
    (
        "Are you still checking my loads? [ACTIVE_TASKS: task_1:find_loads(origin=Denver, destination=Atlanta, equipment=reefer | 3s | checking broker availability)]",
        "Yep, still verifying broker availability for Denver to Atlanta reefers. Should be right back.",
    ),
]

# Diverse general small talk (prevents repetitive canned jokes/goodbyes!)
SMALL_TALK = [
    ("Hi, how are you doing today?", "Doing great, thanks for asking! What are we working on today?"),
    ("Hey there!", "Hey! How can I help you out?"),
    ("What can you help me with?", "I can chat, run quick or long background searches like freight loads, route weather, and market analysis, even several at once while we keep talking."),
    ("Thanks, that's all I needed.", "You're welcome! Have a great day."),
    ("Cool, okay, thank you.", "Happy to help. Reach out anytime."),
    ("No, nothing else for now.", "Sounds good, take care!"),
    ("Can you hear me okay?", "Loud and clear. Go ahead whenever you're ready."),
    ("Tell me a joke.", "I tried to catch fog yesterday, and I mist. Need me to look anything up for you?"),
    ("Got another joke?", "Why did the scarecrow win an award? Because he was outstanding in his field."),
    ("Tell me a quick funny one.", "Parallel lines have so much in common, it's a shame they'll never meet."),
    ("What is fifteen percent of two thousand dollars?", "Fifteen percent of two thousand dollars is three hundred dollars."),
    ("What's the capital of Colorado?", "The capital of Colorado is Denver."),
    ("How many feet are in a mile?", "There are five thousand two hundred eighty feet in a mile."),
    ("Give me a quick fun fact.", "Octopuses have three hearts, and two of them actually stop beating while they swim."),
]


def _tool_tag(name: str, args: Dict[str, Any]) -> str:
    return f"<TOOL name=\"{name}\" args='{json.dumps(args)}' />"


def build_training_examples(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    examples: List[Dict[str, Any]] = []

    for dom in DOMAINS:
        tool_name = dom["tool"]
        meta_tools_res = {"tools": [{"name": tool_name, "description": dom["desc"]}]}
        meta_detail_res = dom["schema"]

        for case in dom["cases"]:
            (
                user_req,
                params1,
                hold1,
                res1,
                summary1,
                bargein_req,
                params2,
                hold2,
                res2,
                summary2,
            ) = case

            # Pattern A: Full 3-hop silent discovery -> execute -> async result
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_req},
                        {"role": "assistant", "content": _tool_tag("get_tools", {"query": dom["query_kw"]})},
                        {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tools] {json.dumps(meta_tools_res)}"},
                        {"role": "assistant", "content": _tool_tag("get_tool_detail", {"name": tool_name})},
                        {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tool_detail] {json.dumps(meta_detail_res)}"},
                        {
                            "role": "assistant",
                            "content": f"{hold1} {_tool_tag('execute', {'name': tool_name, 'params': params1, 'replace_active': False})}",
                        },
                        {"role": "user", "content": f"[TOOL_RESULT task_id=task_1 tool={tool_name}] {json.dumps(res1)}"},
                        {"role": "assistant", "content": summary1},
                    ]
                }
            )

            # Pattern B: Non-blocking side chat WHILE background task runs
            for side_q, side_a in rng.sample(SIDE_CHATS, k=2):
                p_brief = ", ".join(f"{k}={v}" for k, v in params1.items())
                examples.append(
                    {
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_req},
                            {"role": "assistant", "content": _tool_tag("get_tools", {"query": dom["query_kw"]})},
                            {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tools] {json.dumps(meta_tools_res)}"},
                            {"role": "assistant", "content": _tool_tag("get_tool_detail", {"name": tool_name})},
                            {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tool_detail] {json.dumps(meta_detail_res)}"},
                            {
                                "role": "assistant",
                                "content": f"{hold1} {_tool_tag('execute', {'name': tool_name, 'params': params1, 'replace_active': False})}",
                            },
                            {"role": "user", "content": f"{side_q} [ACTIVE_TASKS: task_1:{tool_name}({p_brief} | 3s | running)]"},
                            {"role": "assistant", "content": side_a},
                            {"role": "user", "content": f"[TOOL_RESULT task_id=task_1 tool={tool_name}] {json.dumps(res1)}"},
                            {"role": "assistant", "content": summary1},
                        ]
                    }
                )

            # Pattern C: Mid-search barge-in pivot -> replace_active=true
            p_brief = ", ".join(f"{k}={v}" for k, v in params1.items())
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_req},
                        {"role": "assistant", "content": _tool_tag("get_tools", {"query": dom["query_kw"]})},
                        {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tools] {json.dumps(meta_tools_res)}"},
                        {"role": "assistant", "content": _tool_tag("get_tool_detail", {"name": tool_name})},
                        {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tool_detail] {json.dumps(meta_detail_res)}"},
                        {
                            "role": "assistant",
                            "content": f"{hold1} {_tool_tag('execute', {'name': tool_name, 'params': params1, 'replace_active': False})} [interrupted by user]",
                        },
                        {"role": "user", "content": f"{bargein_req} [ACTIVE_TASKS: task_1:{tool_name}({p_brief} | 2s | running)]"},
                        {
                            "role": "assistant",
                            "content": f"{hold2} {_tool_tag('execute', {'name': tool_name, 'params': params2, 'replace_active': True})}",
                        },
                        {"role": "user", "content": f"[TOOL_RESULT task_id=task_2 tool={tool_name}] {json.dumps(res2)}"},
                        {"role": "assistant", "content": summary2},
                    ]
                }
            )

            # Pattern D: Mid-search cancel all
            examples.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_req},
                        {"role": "assistant", "content": _tool_tag("get_tools", {"query": dom["query_kw"]})},
                        {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tools] {json.dumps(meta_tools_res)}"},
                        {"role": "assistant", "content": _tool_tag("get_tool_detail", {"name": tool_name})},
                        {"role": "user", "content": f"[TOOL_META_RESULT tool=get_tool_detail] {json.dumps(meta_detail_res)}"},
                        {
                            "role": "assistant",
                            "content": f"{hold1} {_tool_tag('execute', {'name': tool_name, 'params': params1, 'replace_active': False})} [interrupted by user]",
                        },
                        {"role": "user", "content": f"Never mind, cancel that. [ACTIVE_TASKS: task_1:{tool_name}({p_brief} | 2s | running)]"},
                        {
                            "role": "assistant",
                            "content": f"Sure, I cancelled that for you. {_tool_tag('cancel', {'task_id': 'all'})} Anything else I can help with?",
                        },
                    ]
                }
            )

    # Pattern F: Parallel multi-tasking (2 tools launched simultaneously + coalesced result!)
    examples.append(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Check reefer loads from Denver to Atlanta and also check the weather along I-70."},
                {"role": "assistant", "content": _tool_tag("get_tools", {"query": "freight load weather"})},
                {
                    "role": "user",
                    "content": '[TOOL_META_RESULT tool=get_tools] {"tools": [{"name": "find_loads", "description": "Search freight load boards."}, {"name": "check_weather", "description": "Check weather along a highway route."}]}',
                },
                {
                    "role": "assistant",
                    "content": f"{_tool_tag('get_tool_detail', {'name': 'find_loads'})} {_tool_tag('get_tool_detail', {'name': 'check_weather'})}",
                },
                {
                    "role": "user",
                    "content": '[TOOL_META_RESULT tool=get_tool_detail] {"name": "find_loads", "parameters": {"properties": {"origin": {}, "destination": {}, "equipment": {}}}}\n[TOOL_META_RESULT tool=get_tool_detail] {"name": "check_weather", "parameters": {"properties": {"route": {}}}}',
                },
                {
                    "role": "assistant",
                    "content": (
                        "I'm starting both in parallel: Denver to Atlanta reefer loads and the I-70 weather forecast. "
                        + _tool_tag("execute", {"name": "find_loads", "params": {"origin": "Denver", "destination": "Atlanta", "equipment": "reefer"}, "replace_active": False})
                        + " "
                        + _tool_tag("execute", {"name": "check_weather", "params": {"route": "I-70 Denver to Atlanta"}, "replace_active": False})
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        '[TOOL_RESULT task_id=task_1 tool=find_loads] {"count": 1, "loads": [{"load_id": "LD-5314", "origin": "Denver, CO", "destination": "Atlanta, GA", "equipment": "reefer", "rate": "$3,820", "miles": "1,402 miles", "pickup": "tomorrow at 6 AM", "broker": "FrontRange Cold"}]}\n'
                        '[TOOL_RESULT task_id=task_2 tool=check_weather] {"location": "I-70 Denver to Atlanta", "forecast": "Clear around Denver at 48 degrees, light crosswinds through Kansas, dry into Atlanta."}'
                    ),
                },
                {
                    "role": "assistant",
                    "content": "Both results are back. FrontRange Cold has a reefer from Denver to Atlanta for 3,820 dollars tomorrow at 6 AM, and I-70 looks clear around Denver with light crosswinds in Kansas and dry roads into Atlanta. Want to put a hold on that load?",
                },
            ]
        }
    )

    # Pattern G: Add a 2nd parallel task while a long-running task is ALREADY running + selective cancel!
    examples.append(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Start a deep market analysis on Denver to Atlanta reefers."},
                {
                    "role": "assistant",
                    "content": f"Starting that deep market analysis for Denver to Atlanta reefers now; it takes about fifteen seconds. {_tool_tag('execute', {'name': 'deep_research', 'params': {'topic': 'Denver to Atlanta reefer market rates'}, 'replace_active': False})}",
                },
                {
                    "role": "user",
                    "content": "While that runs, also check the weather along I-70. [ACTIVE_TASKS: task_1:deep_research(topic=Denver to Atlanta reefer market rates | 3s | stage 1 of 3: pulling spot-market rate history)]",
                },
                {
                    "role": "assistant",
                    "content": f"Adding the I-70 weather check alongside your market analysis. {_tool_tag('execute', {'name': 'check_weather', 'params': {'route': 'I-70'}, 'replace_active': False})}",
                },
                {
                    "role": "user",
                    "content": "Actually cancel the weather check, keep the market analysis running. [ACTIVE_TASKS: task_1:deep_research(topic=Denver to Atlanta reefer market rates | 6s | stage 2 of 3: comparing diesel prices); task_2:check_weather(route=I-70 | 2s | fetching forecast for I-70)]",
                },
                {
                    "role": "assistant",
                    "content": f"Cancelled the I-70 weather check, and your Denver to Atlanta market analysis is still running on stage two of three. {_tool_tag('cancel', {'task_id': 'task_2'})}",
                },
            ]
        }
    )

    # Pattern G2: Additional diverse selective-cancel examples (ensures model ALWAYS emits <TOOL name="cancel" args='{"task_id": "..."}' />)
    selective_cancels = [
        (
            "Actually stop the weather check, keep the load search going. [ACTIVE_TASKS: task_1:find_loads(origin=Dallas, destination=Atlanta, equipment=flatbed | 3s | checking broker availability); task_2:check_weather(route=I-20 | 2s | fetching forecast for I-20)]",
            "No problem, cancelling the I-20 weather check while your Dallas to Atlanta flatbed search keeps running.",
            "task_2",
        ),
        (
            "Drop the deep market analysis, just keep the weather check. [ACTIVE_TASKS: task_1:deep_research(topic=Chicago to Miami reefer rates | 5s | stage 2 of 3: comparing diesel prices); task_2:check_weather(route=Chicago to Miami | 2s | fetching forecast)]",
            "Got it, stopping the market analysis and keeping the Chicago to Miami weather check running.",
            "task_1",
        ),
        (
            "Cancel the Chicago to Miami search, keep Dallas to Atlanta. [ACTIVE_TASKS: task_1:find_loads(origin=Dallas, destination=Atlanta, equipment=flatbed | 3s | scanning load boards); task_2:find_loads(origin=Chicago, destination=Miami, equipment=flatbed | 3s | scanning load boards)]",
            "Done, cancelled the Chicago to Miami search and kept Dallas to Atlanta running.",
            "task_2",
        ),
        (
            "Cancel the weather check and keep the deep research running. [ACTIVE_TASKS: task_1:deep_research(topic=Denver to Atlanta reefer market rates | 6s | stage 2 of 3: comparing diesel prices); task_2:check_weather(route=I-70 Denver to Atlanta | 2s | fetching forecast)]",
            "Cancelling the I-70 weather check now; your Denver to Atlanta market analysis is still on stage two of three.",
            "task_2",
        ),
    ]
    for sc_u, sc_a, sc_tid in selective_cancels:
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": sc_u},
                    {"role": "assistant", "content": f"{sc_a} {_tool_tag('cancel', {'task_id': sc_tid})}"},
                ]
            }
        )

    # Pattern H: Parallel same-tool searches (compare two lanes at once with replace_active=false!)
    examples.append(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Compare flatbed loads from Dallas to Atlanta and Chicago to Miami at the same time."},
                {
                    "role": "assistant",
                    "content": (
                        "Running both flatbed searches in parallel: Dallas to Atlanta and Chicago to Miami. "
                        + _tool_tag("execute", {"name": "find_loads", "params": {"origin": "Dallas", "destination": "Atlanta", "equipment": "flatbed"}, "replace_active": False})
                        + " "
                        + _tool_tag("execute", {"name": "find_loads", "params": {"origin": "Chicago", "destination": "Miami", "equipment": "flatbed"}, "replace_active": False})
                    ),
                },
            ]
        }
    )

    # Pattern I: Long-running task progress updates
    for pq, pa in PROGRESS_CHATS:
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": pq},
                    {"role": "assistant", "content": pa},
                ]
            }
        )

    # Pattern J: Diverse pure conversational turns (no unnecessary tools, zero repetition!)
    for u_txt, a_txt in SMALL_TALK:
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": u_txt},
                    {"role": "assistant", "content": a_txt},
                ]
            }
        )

    # Unroll every multi-turn dialogue into prefix -> single final assistant target
    unrolled: List[Dict[str, Any]] = []
    seen_keys = set()
    for ex in examples:
        msgs = ex["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                prefix = msgs[: i + 1]
                key = json.dumps(prefix, sort_keys=True)
                if key not in seen_keys:
                    seen_keys.add(key)
                    unrolled.append({"messages": prefix})

    rng.shuffle(unrolled)
    return unrolled


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diverse MLX LoRA dataset for long-running & parallel voice dialogue.")
    parser.add_argument("--out_dir", type=str, default="artifacts/qwen3_duplex_lora_data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_examples = build_training_examples(seed=args.seed)
    n_val = max(12, len(all_examples) // 6)
    valid_examples = all_examples[:n_val]
    train_examples = all_examples[n_val:]

    for split_name, rows in (("train", train_examples), ("valid", valid_examples)):
        out_path = out_dir / f"{split_name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):3d} unique unrolled examples -> {out_path}")


if __name__ == "__main__":
    main()
