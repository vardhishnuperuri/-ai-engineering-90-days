"""Real LangGraph StateGraph topology and conditional transitions."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from nodes import MAX_EXECUTION_STEPS, MAX_REPLANS, MAX_RETRIES, WorkflowNodes
from state import GraphState, validate_state
from tools import LocalTools


def route_after_plan(raw_state: dict[str, Any]) -> str:
    state = validate_state(raw_state)
    return "finalize" if state.error or not state.plan else "execute"


def route_after_execute(raw_state: dict[str, Any]) -> str:
    state = validate_state(raw_state)
    if state.approval_status == "pending":
        return "approval"
    if state.approval_status == "rejected":
        return "finalize"
    if state.error:
        if state.replan_requested:
            return "plan" if state.replan_count < MAX_REPLANS and state.execution_steps < MAX_EXECUTION_STEPS else "finalize"
        return "execute" if state.retry_count <= MAX_RETRIES and state.execution_steps < MAX_EXECUTION_STEPS else "finalize"
    if state.execution_steps >= MAX_EXECUTION_STEPS and state.current_step < len(state.plan):
        return "finalize"
    if state.current_step >= len(state.plan):
        return "evaluate"
    return "execute"


def route_after_approval(raw_state: dict[str, Any]) -> str:
    state = validate_state(raw_state)
    return "execute" if state.approval_status == "approved" else "finalize"


def route_after_evaluate(raw_state: dict[str, Any]) -> str:
    state = validate_state(raw_state)
    if state.objective_complete:
        return "finalize"
    if state.replan_requested and state.replan_count < MAX_REPLANS and state.execution_steps < MAX_EXECUTION_STEPS:
        return "plan"
    return "finalize"


def build_graph(checkpointer: Any, client: Any, model: str, tools: LocalTools):
    """Build and compile the stateful graph with a durable checkpointer."""
    nodes = WorkflowNodes(client, model, tools)
    builder = StateGraph(GraphState)
    builder.add_node("plan", nodes.plan)
    builder.add_node("execute", nodes.execute)
    builder.add_node("evaluate", nodes.evaluate)
    builder.add_node("approval", nodes.approval)
    builder.add_node("finalize", nodes.finalize)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", route_after_plan, {"execute": "execute", "finalize": "finalize"})
    builder.add_conditional_edges("execute", route_after_execute,
                                  {"execute": "execute", "evaluate": "evaluate", "approval": "approval", "plan": "plan", "finalize": "finalize"})
    builder.add_conditional_edges("approval", route_after_approval, {"execute": "execute", "finalize": "finalize"})
    builder.add_conditional_edges("evaluate", route_after_evaluate, {"plan": "plan", "finalize": "finalize"})
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)
