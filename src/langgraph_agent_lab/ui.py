"""Streamlit UI for LangGraph Agent demo with HITL approval."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st
import yaml
from langgraph.types import Command

# Fix import path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langgraph_agent_lab.graph import build_graph
from langgraph_agent_lab.persistence import build_checkpointer
from langgraph_agent_lab.state import Scenario, initial_state

def load_config(config_path: str = "configs/lab.yaml") -> dict:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

def run_query_with_interrupt(query: str, checkpointer, thread_id: str):
    """Run graph with interrupt support for HITL."""
    cfg = load_config()
    graph = build_graph(checkpointer=checkpointer)

    scenario = Scenario(
        id="demo",
        query=query,
        expected_route="risky",
        requires_approval=True,
        should_retry=False,
    )
    state = initial_state(scenario)
    state["thread_id"] = thread_id
    run_config = {"configurable": {"thread_id": thread_id}}

    # Invoke and check for interrupt
    result = graph.invoke(state, config=run_config)

    # If interrupted, store interrupt info in session
    if "__interrupt__" in result and result["__interrupt__"]:
        interrupt_info = result["__interrupt__"][0]
        return {"interrupted": True, "interrupt": interrupt_info, "thread_id": thread_id}

    return {"interrupted": False, "result": result}

def resume_with_approval(thread_id: str, approved: bool, checkpointer, edited_action: str | None = None):
    """Resume graph after human approval decision."""
    graph = build_graph(checkpointer=checkpointer)
    run_config = {"configurable": {"thread_id": thread_id}}

    if edited_action:
        resume_value = {"approved": approved, "comment": "edited", "edited_action": edited_action}
    else:
        resume_value = {"approved": approved, "comment": "approved via UI"}

    result = graph.invoke(Command(resume=resume_value), config=run_config)
    return result

def run_query_simple(query: str, checkpointer, thread_id: str | None = None):
    """Run graph without interrupt (simple mode)."""
    cfg = load_config()
    graph = build_graph(checkpointer=checkpointer)

    scenario = Scenario(
        id="demo",
        query=query,
        expected_route="simple",
        requires_approval=False,
        should_retry=False,
    )
    state = initial_state(scenario)
    if thread_id:
        state["thread_id"] = thread_id
    run_config = {"configurable": {"thread_id": state["thread_id"]}}

    result = graph.invoke(state, config=run_config)
    return result

# --- Streamlit UI ---
st.set_page_config(page_title="LangGraph Agent - HITL Demo", page_icon="🤖")
st.title("LangGraph Agent - Human-in-the-Loop Demo")

# Session state for thread management
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = None
if "interrupt_info" not in st.session_state:
    st.session_state.interrupt_info = None
if "message_history" not in st.session_state:
    st.session_state.message_history = []

# Sidebar: checkpointer config
with st.sidebar:
    st.header("Configuration")
    checkpointer_kind = st.selectbox("Checkpointer", ["memory", "sqlite"], index=0)
    if st.button("Init Checkpointer"):
        st.session_state.checkpointer = build_checkpointer(checkpointer_kind)
        st.success(f"Checkpointer: {checkpointer_kind}")

    st.divider()
    st.header("Thread Info")
    if st.session_state.thread_id:
        st.text(f"Thread: {st.session_state.thread_id}")
    else:
        st.text("No active thread")

# Main: Query input
st.header("Submit Query")
query = st.text_area(
    "Support ticket query:",
    placeholder="Refund this customer and send confirmation email",
    help="Try risky queries like 'Refund this customer' to trigger approval interrupt",
)

col1, col2 = st.columns(2)
with col1:
    submit_simple = st.button("Submit (Simple)", type="secondary")
with col2:
    submit_risky = st.button("Submit (Risky + HITL)", type="primary")

if submit_simple and query:
    if not st.session_state.checkpointer:
        st.session_state.checkpointer = build_checkpointer("memory")

    thread_id = f"thread-{hash(query) % 10000:04d}"
    st.session_state.thread_id = thread_id

    with st.spinner("Processing..."):
        try:
            result = run_query_simple(query, st.session_state.checkpointer, thread_id)
            st.session_state.message_history.append({"query": query, "result": result})
            st.success(f"Done! Route: {result.get('route', 'unknown')}")
        except Exception as e:
            st.error(f"Error: {e}")

if submit_risky and query:
    if not st.session_state.checkpointer:
        st.session_state.checkpointer = build_checkpointer("memory")

    thread_id = f"thread-{hash(query) % 10000:04d}-risky"
    st.session_state.thread_id = thread_id

    with st.spinner("Processing..."):
        try:
            response = run_query_with_interrupt(query, st.session_state.checkpointer, thread_id)

            if response.get("interrupted"):
                st.session_state.interrupt_info = response["interrupt"]
                st.session_state.thread_id = response["thread_id"]
                st.warning("⏸️ Graph interrupted - approval required")
            else:
                st.success(f"Done! Route: {response['result'].get('route', 'unknown')}")
                st.session_state.message_history.append({"query": query, "result": response["result"]})
        except Exception as e:
            st.error(f"Error: {e}")

# HITL Approval Panel
if st.session_state.interrupt_info:
    st.divider()
    st.header("⏸️ Approval Required")

    interrupt_val = st.session_state.interrupt_info.get("value", {})
    if isinstance(interrupt_val, dict):
        st.json(interrupt_val)
        proposed = interrupt_val.get("proposed_action", "Unknown action")
        risk = interrupt_val.get("risk_level", "unknown")
    else:
        st.write(f"**Question:** {st.session_state.interrupt_info}")
        proposed = "Action requiring approval"
        risk = "unknown"

    st.markdown(f"**Proposed Action:** {proposed}")
    st.markdown(f"**Risk Level:** {risk}")

    st.divider()
    st.subheader("Your Decision")

    # Approve button
    if st.button("✅ Approve", type="primary"):
        try:
            result = resume_with_approval(
                st.session_state.thread_id,
                approved=True,
                checkpointer=st.session_state.checkpointer,
            )
            st.session_state.interrupt_info = None
            st.success(f"Approved! Final answer: {result.get('final_answer', 'N/A')}")
            st.session_state.message_history.append(
                {"query": "APPROVED", "result": result, "approved": True}
            )
        except Exception as e:
            st.error(f"Error resuming: {e}")

    # Reject button
    if st.button("❌ Reject"):
        try:
            result = resume_with_approval(
                st.session_state.thread_id,
                approved=False,
                checkpointer=st.session_state.checkpointer,
            )
            st.session_state.interrupt_info = None
            st.info(f"Rejected. Response: {result.get('final_answer', result.get('pending_question', 'N/A'))}")
            st.session_state.message_history.append(
                {"query": "REJECTED", "result": result, "approved": False}
            )
        except Exception as e:
            st.error(f"Error resuming: {e}")

    # Edit & Approve
    st.divider()
    st.subheader("✏️ Edit & Approve")
    edited_action = st.text_area("Edit proposed action before approving:")
    if st.button("Submit Edited Action", type="secondary"):
        try:
            result = resume_with_approval(
                st.session_state.thread_id,
                approved=True,
                checkpointer=st.session_state.checkpointer,
                edited_action=edited_action,
            )
            st.session_state.interrupt_info = None
            st.success(f"Approved with edit! Final answer: {result.get('final_answer', 'N/A')}")
            st.session_state.message_history.append(
                {"query": f"EDITED: {edited_action[:50]}", "result": result, "approved": True}
            )
        except Exception as e:
            st.error(f"Error resuming: {e}")

# History
if st.session_state.message_history:
    st.divider()
    st.header("History")
    for i, item in enumerate(st.session_state.message_history):
        with st.expander(f"Query: {item['query'][:60]}...", expanded=False):
            result = item["result"]
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Route", result.get("route", "unknown"))
            with col_b:
                st.metric("Attempts", result.get("attempt", 0))
            st.json({k: v for k, v in result.items() if k not in ["messages", "events"]})
