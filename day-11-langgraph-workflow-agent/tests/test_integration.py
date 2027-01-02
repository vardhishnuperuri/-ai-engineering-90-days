from __future__ import annotations

import json
from types import SimpleNamespace

from checkpointer import open_checkpointer
from graph import build_graph
from state import WorkflowState
from tools import LocalTools, ToolFailure


class FakeModels:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        value = self.texts.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(text=value)


def test_complete_graph_runs_plan_tools_evaluate_and_finalize_offline(tmp_path):
    planned = {"steps": [
        {"step_id": "find guide", "description": "Find date", "tool": "document_search",
         "arguments": json.dumps({"query": "Lantern Festival", "filename": "sample_guide.txt"})},
        {"step_id": "summarize guide", "description": "Summarize results", "tool": "summarize",
         "arguments": json.dumps({"text": "${find guide}"})},
    ]}
    models = FakeModels(json.dumps(planned), json.dumps({"complete": True, "reason": "Date and summary were found."}),
                        "The Lantern Festival is in October. The team meets at 9 AM and brings notebooks.")
    with open_checkpointer(tmp_path / "checkpoints.sqlite3") as saver:
        graph = build_graph(saver, SimpleNamespace(models=models), "fake-model",
                            LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3"))
        workflow = WorkflowState(workflow_id="integration", objective="Find the festival date and summarize the guide")
        result = graph.invoke(workflow.model_dump(mode="json"), {"configurable": {"thread_id": "integration"}}, durability="sync")
    assert result["objective_complete"] is True
    assert result["completed_steps"] == ["find guide", "summarize guide"]
    assert result["execution_steps"] == 2
    assert "October" in result["final_result"]
    assert len(models.calls) == 3


def test_planner_to_tool_integration_uses_optional_filename_and_prior_result(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.txt").write_text("The Lantern Festival is held in October. The workshop meets at 9 AM.", encoding="utf-8")
    plan = {"steps": [
        {"step_id": "find_guide", "description": "Find the festival date", "tool": "document_search",
         "arguments": {"query": "Lantern Festival date"}},
        {"step_id": "summarize_guide", "description": "Summarize the found text", "tool": "summarize",
         "arguments": {"text": "${find_guide}"}},
    ]}
    models = FakeModels(json.dumps(plan), json.dumps({"complete": True, "reason": "Found and summarized the guide."}),
                        "The Lantern Festival is held in October, and the workshop meets at 9 AM.")
    with open_checkpointer(tmp_path / "checkpoints.sqlite3") as saver:
        graph = build_graph(saver, SimpleNamespace(models=models), "fake-model",
                            LocalTools(docs, tmp_path / "memory.sqlite3"))
        initial = WorkflowState(workflow_id="tool-contract", objective="Find and summarize the guide")
        result = graph.invoke(initial.model_dump(mode="json"),
                              {"configurable": {"thread_id": "tool-contract"}}, durability="sync")

    assert result["objective_complete"] is True
    assert result["completed_steps"] == ["find_guide", "summarize_guide"]
    assert result["execution_steps"] == 2
    assert "Lantern Festival" in result["execution_history"][0]["detail"]


def test_repeated_invalid_tool_arguments_replan_without_spending_execution_budget(tmp_path):
    invalid_plan = {"steps": [{"step_id": "search", "description": "Search", "tool": "document_search",
                               "arguments": {"filename": "sample_knowledge.txt"}}]}
    models = FakeModels(json.dumps(invalid_plan), json.dumps(invalid_plan), json.dumps(invalid_plan))
    with open_checkpointer(tmp_path / "checkpoints.sqlite3") as saver:
        graph = build_graph(saver, SimpleNamespace(models=models), "fake-model",
                            LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3"))
        initial = WorkflowState(workflow_id="invalid-tool-args", objective="Search the guide")
        result = graph.invoke(initial.model_dump(mode="json"),
                              {"configurable": {"thread_id": "invalid-tool-args"}}, durability="sync")

    assert result["final_result"].startswith("Workflow incomplete: document_search arguments invalid (missing required field(s): query)")
    assert result["replan_count"] == 2
    assert result["execution_steps"] == 0
    assert result["retry_count"] == 0
    assert len(models.calls) == 3
    assert [item["status"] for item in result["execution_history"]].count("invalid_arguments") == 3


def test_provider_failure_is_recorded_at_planning_stage(tmp_path):
    models = FakeModels(RuntimeError("sensitive request details"))
    with open_checkpointer(tmp_path / "checkpoints.sqlite3") as saver:
        graph = build_graph(saver, SimpleNamespace(models=models), "fake-model",
                            LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3"))
        workflow = WorkflowState(workflow_id="failure", objective="Do not hide provider errors")
        result = graph.invoke(workflow.model_dump(mode="json"), {"configurable": {"thread_id": "failure"}}, durability="sync")
    assert "Gemini planning failed (RuntimeError)" in result["error"]
    assert "sensitive request details" not in result["error"]
    assert result["final_result"].startswith("Workflow incomplete:")


def test_graph_finalizes_clear_planner_validation_failure(tmp_path):
    malformed_plan = json.dumps({"steps": [{"step_id": "search", "description": "Search", "tool": "document_search"}]})
    models = FakeModels(malformed_plan)
    with open_checkpointer(tmp_path / "checkpoints.sqlite3") as saver:
        graph = build_graph(saver, SimpleNamespace(models=models), "fake-model",
                            LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3"))
        workflow = WorkflowState(workflow_id="invalid-plan", objective="Search documents")
        result = graph.invoke(workflow.model_dump(mode="json"),
                              {"configurable": {"thread_id": "invalid-plan"}}, durability="sync")

    assert result["error"] == "Gemini planning response validation failed: steps.0.arguments is required."
    assert result["final_result"] == f"Workflow incomplete: {result['error']}"
    assert result["plan"] == []
    assert len(models.calls) == 1


def test_failed_step_uses_two_retries_then_replans(tmp_path):
    calls = []

    class FlakyTools(LocalTools):
        def execute(self, step, state):
            calls.append(step.step_id)
            if step.step_id == "missing source":
                raise ToolFailure("source file is unavailable")
            return "recovered output"

    first_plan = {"steps": [{"step_id": "missing source", "description": "Read source", "tool": "document_search",
                             "arguments": json.dumps({"query": "not present", "filename": None})}]}
    recovery_plan = {"steps": [{"step_id": "fallback", "description": "Use fallback", "tool": "summarize",
                                 "arguments": json.dumps({"text": "Fallback evidence."})}]}
    models = FakeModels(json.dumps(first_plan), json.dumps(recovery_plan),
                        json.dumps({"complete": True, "reason": "Recovered."}), "Recovered successfully.")
    with open_checkpointer(tmp_path / "checkpoints.sqlite3") as saver:
        graph = build_graph(saver, SimpleNamespace(models=models), "fake-model",
                            FlakyTools(tmp_path / "docs", tmp_path / "memory.sqlite3"))
        initial = WorkflowState(workflow_id="replan-test", objective="Find requested information").model_dump(mode="json")
        result = graph.invoke(initial, {"configurable": {"thread_id": "replan-test"}}, durability="sync")
    assert calls == ["missing source", "missing source", "missing source", "fallback"]
    assert result["retry_count"] == 0
    assert result["replan_count"] == 1
    assert result["execution_steps"] == 4
    assert result["objective_complete"] is True
    assert [event["status"] for event in result["execution_history"]].count("retrying") == 2
    assert "fallback" in result["completed_steps"]
