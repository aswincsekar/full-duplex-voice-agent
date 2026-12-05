"""Unit tests for the scalable 16-tool BM25 registry and real tools."""

from __future__ import annotations

import threading
from pathlib import Path

from agents.background_worker import build_default_task_manager
from agents.real_tools import NOTES_PATH


def test_bm25_tool_discovery_across_16_tools():
    mgr = build_default_task_manager()
    tools = mgr.list_tools()
    assert len(tools) >= 16, f"Expected >=16 tools, got {len(tools)}: {tools}"

    # Overview query returns categories cleanly (and handle_meta_command prints without KeyError)
    ov = mgr.get_tools("all")
    assert ov["total_tools"] >= 16
    assert "weather" in ov["categories"]
    assert "freight_and_logistics" in ov["categories"]
    s_res, is_a = mgr.handle_meta_command({"action": "TOOL", "name": "get_tools", "args": {"query": "all"}})
    assert s_res is not None and not is_a

    # Domain queries retrieve the exact right top tool + inline signature
    cases = [
        ("weather forecast Pune", "check_weather"),
        ("truck freight Dallas Atlanta", "find_loads"),
        ("multiply divide margin math", "calculate"),
        ("convert miles to kilometers", "convert_units"),
        ("what time is it in Tokyo clock", "get_time"),
        ("set a countdown alarm timer", "set_timer"),
        ("save a todo reminder note", "save_note"),
        ("mac battery cpu disk status", "system_status"),
        ("highway drive distance hours", "estimate_route"),
    ]
    for query, expected in cases:
        res = mgr.get_tools(query, top_k=5)
        names = [t["name"] for t in res["tools"]]
        assert expected in names[:2], f"Query {query!r} expected {expected!r} in top-2, got {names}"
        assert "sig" in res["tools"][0] and "(" in res["tools"][0]["sig"]


def test_find_loads_does_not_default_to_flatbed():
    mgr = build_default_task_manager()
    spec = mgr._specs["find_loads"]
    assert "equipment" not in spec.example_params
    assert "equipment?" in spec.signature

    # Run synchronously via fn with zero sleep check (cancel_event=Event())
    # Actually test directly on SAMPLE_LOAD_BOARD filtering by omitting sleep via short check:
    detail = mgr.get_tool_detail("find_loads")
    assert detail["parameters"]["required"] == ["origin", "destination"]


def test_real_local_tools_execute_cleanly(tmp_path, monkeypatch):
    import agents.real_tools as rt

    monkeypatch.setattr(rt, "NOTES_PATH", tmp_path / "notes.json")
    mgr = build_default_task_manager()
    ev = threading.Event()

    calc = mgr._specs["calculate"].fn({"expression": "2890 / 781"}, ev)
    assert abs(float(calc["result"]) - 3.7004) < 1e-3

    conv = mgr._specs["convert_units"].fn({"value": 100, "from_unit": "miles", "to_unit": "km"}, ev)
    assert "160.93" in conv["result"]

    tm = mgr._specs["get_time"].fn({"city": "Pune"}, ev)
    assert tm["timezone"] == "Asia/Kolkata" and tm["time"]

    saved = mgr._specs["save_note"].fn({"text": "Test voice reminder"}, ev)
    assert saved["saved"] is True
    read = mgr._specs["read_notes"].fn({}, ev)
    assert read["count"] == 1 and read["notes"][0]["text"] == "Test voice reminder"

    route = mgr._specs["estimate_route"].fn({"origin": "Dallas", "destination": "Atlanta"}, ev)
    assert "miles" in route["estimated_distance"] and route["hos_driving_days"] >= 1

    sys_st = mgr._specs["system_status"].fn({}, ev)
    assert "disk_free" in sys_st and "cpu_load_1m" in sys_st


def test_direct_registered_tool_tag_dispatches_parallel():
    results = []
    mgr = build_default_task_manager(on_result=lambda tid, name, res: results.append((tid, name, res)))
    # Simulate `<TOOL name="calculate" args='{"expression": "6 * 7"}' />` directly without execute wrapper
    sync_res, is_async = mgr.handle_meta_command({"action": "TOOL", "name": "calculate", "args": {"expression": "6 * 7"}})
    assert sync_res is None and is_async is True
    # Also simulate parallel second direct call
    sync_res2, is_async2 = mgr.handle_meta_command({"action": "TOOL", "name": "get_time", "args": {"city": "Pune"}})
    assert sync_res2 is None and is_async2 is True
    import time
    for _ in range(30):
        if len(results) >= 2:
            break
        time.sleep(0.05)
    names = {r[1] for r in results}
    assert names == {"calculate", "get_time"}, f"Expected both parallel tools to complete, got {results}"

