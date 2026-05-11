#!/usr/bin/env python3
"""Crash-recover and time-travel demo.

Usage:
    python demos/crash_recover.py --crash-recover    # uses LANGGRAPH_INTERRUPT=true for real interrupt
    python demos/crash_recover.py --time-travel      # shows get_state_history + update_state
    python demos/crash_recover.py --demo             # run both
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from langgraph.types import Command
from langgraph_agent_lab.graph import build_graph
from langgraph_agent_lab.persistence import build_checkpointer
from langgraph_agent_lab.state import Scenario, initial_state

THREAD_ID = "crash-recover-demo"

def demo_crash_recover_sqlite():
    """Demo crash-resume: hit real interrupt, simulate crash, resume with same thread_id."""
    print("=" * 60)
    print("CRASH-RECOVER DEMO: LANGGRAPH_INTERRUPT + SQLite resume")
    print("=" * 60)

    db_path = "/tmp/crash_recover_demo.db"
    if Path(db_path).exists():
        Path(db_path).unlink()

    checkpointer = build_checkpointer("sqlite", db_path)
    graph = build_graph(checkpointer=checkpointer)

    query = "Refund this customer and send confirmation email"
    scenario = Scenario(
        id="crash-demo",
        query=query,
        expected_route="risky",
        requires_approval=True,
        should_retry=False,
    )
    state = initial_state(scenario)
    state["thread_id"] = THREAD_ID
    run_config = {"configurable": {"thread_id": THREAD_ID}}

    print(f"\n[1] Run graph with LANGGRAPH_INTERRUPT=true (thread_id={THREAD_ID})...")
    result = graph.invoke(state, config=run_config)

    if "__interrupt__" in result and result["__interrupt__"]:
        intr = result["__interrupt__"][0]
        val = intr.value if hasattr(intr, "value") else intr
        print(f"\n    ⏸️  INTERRUPTED at approval node")
        print(f"       proposed_action: {val.get('proposed_action')}")
        print(f"       risk_level: {val.get('risk_level')}")
        print(f"       State saved to SQLite at: {db_path}")
        print(f"       To simulate crash: kill process here, restart with same DB")

        print("\n[2] Simulating crash + resume with approval=True...")
        checkpointer2 = build_checkpointer("sqlite", db_path)
        graph2 = build_graph(checkpointer=checkpointer2)

        resumed = graph2.invoke(
            Command(resume={"approved": True, "comment": "auto-approved for demo"}),
            config=run_config,
        )
        print(f"\n[3] Resumed!")
        print(f"    route={resumed.get('route')}")
        print(f"    approval_observed={resumed.get('approval') is not None}")
        print(f"    final_answer={resumed.get('final_answer')}")
        return

    print(f"\n[OK] Completed. route={result.get('route')}")

def demo_time_travel():
    """Demo time-travel using get_state_history() and update_state()."""
    print("\n" + "=" * 60)
    print("TIME-TRAVEL DEMO: get_state_history() + update_state()")
    print("=" * 60)

    db_path = "/tmp/time_travel_demo.db"
    if Path(db_path).exists():
        Path(db_path).unlink()

    checkpointer = build_checkpointer("sqlite", db_path)
    graph = build_graph(checkpointer=checkpointer)

    query = "How do I reset my password?"
    scenario = Scenario(
        id="time-travel",
        query=query,
        expected_route="simple",
        requires_approval=False,
        should_retry=False,
    )
    state = initial_state(scenario)
    thread_id = "time-travel-demo"
    state["thread_id"] = thread_id
    run_config = {"configurable": {"thread_id": thread_id}}

    print(f"\n[1] Run simple scenario (thread_id={thread_id})...")
    result = graph.invoke(state, config=run_config)
    events = result.get("events", [])
    print(f"    route={result.get('route')}, nodes visited={len(events)}")
    print(f"    event nodes: {[e.get('node') for e in events]}")

    print(f"\n[2] Get state history...")
    history = list(graph.get_state_history(run_config))
    print(f"    Total checkpoints: {len(history)}")
    for i, cp in enumerate(history):
        print(f"    [{i}] next={cp.next}")

    if len(history) >= 2:
        before_final = history[-2]
        print(f"\n[3] Replay from checkpoint {len(history) - 2} (before finalize)...")
        replay_result = graph.invoke(None, before_final.config)
        print(f"    route={replay_result.get('route')}")
        print(f"    event nodes: {[e.get('node') for e in replay_result.get('events', [])]}")

        print(f"\n[4] Fork: update state with new query...")
        fork_config = graph.update_state(
            before_final.config,
            {"query": "Modified: How to change my email?"},
        )
        fork_result = graph.invoke(None, fork_config)
        print(f"    Fork route={fork_result.get('route')}, query={fork_result.get('query')}")

        print(f"\n[5] Replay from before classify (fork point)...")
        before_classify = history[-4] if len(history) >= 4 else history[0]
        print(f"    checkpoint next={before_classify.next}")
        replay2 = graph.invoke(None, before_classify.config)
        print(f"    route={replay2.get('route')}")

def main():
    parser = argparse.ArgumentParser(description="Crash-recover and time-travel demos")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="Run both demos")
    group.add_argument("--crash-recover", action="store_true", help="Run crash-recover with interrupt")
    group.add_argument("--time-travel", action="store_true", help="Run time-travel replay")
    args = parser.parse_args()

    if args.demo or args.crash_recover:
        demo_crash_recover_sqlite()
    if args.demo or args.time_travel:
        demo_time_travel()

    if not any([args.demo, args.crash_recover, args.time_travel]):
        parser.print_help()

if __name__ == "__main__":
    main()
