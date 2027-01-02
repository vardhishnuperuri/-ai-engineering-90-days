from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from graph import build_graph, route_after_approval, route_after_execute, route_after_evaluate, route_after_plan
from state import WorkflowState
from tools import LocalTools


class NoCallModels:
    def generate_content(self, **_kwargs):
        raise AssertionError("No model call expected in routing test")


def make_graph(tmp_path):
    tools = LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3")
    return build_graph(None, SimpleNamespace(models=NoCallModels()), "fake", tools)


def test_graph_has_explicit_langgraph_nodes_and_compiled_edges(tmp_path):
    graph = make_graph(tmp_path)
    nodes = set(graph.get_graph().nodes)
    assert {"plan", "execute", "evaluate", "approval", "finalize"} <= nodes


def test_conditional_routes_cover_approval_retry_replan_and_termination():
    base = WorkflowState(workflow_id="w1", objective="Do work", plan=[]).model_dump(mode="json")
    assert route_after_plan(base) == "finalize"
    pending = {**base, "approval_status": "pending", "pending_action": {"step_id": "save", "description": "save", "tool": "memory_save", "arguments": {"key": "x", "fact": "y"}, "requires_approval": True}}
    assert route_after_execute(pending) == "approval"
    approved = {**pending, "approval_status": "approved"}
    assert route_after_approval(approved) == "execute"
    rejected = {**base, "approval_status": "rejected"}
    assert route_after_approval(rejected) == "finalize"
    done = {**base, "objective_complete": True}
    assert route_after_evaluate(done) == "finalize"
    retry = {**base, "plan": [{"step_id": "s1", "description": "run", "tool": "calculator", "arguments": {"operation": "add", "a": 1, "b": 2}}],
             "error": "temporary failure", "retry_count": 1, "execution_steps": 1}
    assert route_after_execute(retry) == "execute"
    exhausted = {**retry, "retry_count": 2, "replan_requested": True}
    assert route_after_execute(exhausted) == "plan"


def test_invalid_state_transition_is_rejected():
    with pytest.raises(ValueError):
        WorkflowState(workflow_id="w1", objective="Do work", approval_status="pending")
    with pytest.raises(ValueError):
        WorkflowState(workflow_id="w1", objective="Do work", retry_count=3)

