from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from nodes import WorkflowNodes
from state import WorkflowState
from tools import LocalTools


def step(step_id, tool, args):
    return {"step_id": step_id, "description": step_id, "tool": tool, "arguments": json.dumps(args)}


class FakeModels:
    def __init__(self, *values):
        self.values = list(values)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(text=value)


def node_set(tmp_path, *answers):
    models = FakeModels(*answers)
    client = SimpleNamespace(models=models)
    tools = LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3")
    return WorkflowNodes(client, "fake-model", tools), models


def test_plan_node_uses_gemini_json_and_pydantic_validation(tmp_path):
    raw = json.dumps({"steps": [step("sum values", "calculator", {"operation": "add", "a": 2, "b": 3})]})
    nodes, models = node_set(tmp_path, raw)
    state = WorkflowState(workflow_id="w1", objective="Add values").model_dump(mode="json")
    updated = nodes.plan(state)
    assert updated["plan"][0]["step_id"] == "sum values"
    assert updated["plan"][0]["arguments"] == {"operation": "add", "a": 2, "b": 3}
    assert models.calls[0]["config"]["response_mime_type"] == "application/json"
    assert models.calls[0]["config"]["response_json_schema"]["properties"]["steps"]["items"]["properties"]["arguments"]["type"] == "object"
    prompt = json.loads(models.calls[0]["contents"])
    contracts = {item["name"]: item for item in prompt["available_tools"]}
    assert "optional" in contracts["document_search"]["description"].casefold()
    assert contracts["calculator"]["example"] == {"operation": "multiply", "a": 148, "b": 37}


@pytest.mark.parametrize("arguments", [
    {"operation": "add", "a": 2, "b": 3},
    json.dumps({"operation": "add", "a": 2, "b": 3}),
])
def test_plan_normalizes_object_and_json_string_arguments(tmp_path, arguments):
    raw = json.dumps({"steps": [{"step_id": "sum", "description": "Add", "tool": "calculator", "arguments": arguments}]})
    nodes, _ = node_set(tmp_path, raw)
    state = WorkflowState(workflow_id="w1", objective="Add values").model_dump(mode="json")

    updated = nodes.plan(state)

    assert updated["plan"][0]["arguments"] == {"operation": "add", "a": 2, "b": 3}
    assert updated["error"] == ""


@pytest.mark.parametrize(("arguments", "message"), [
    (None, "steps.0.arguments is required"),
    ("{not valid json", "steps.0.arguments must contain a valid JSON object"),
    (["operation", "add"], "steps.0.arguments must be a JSON object"),
    ("[1, 2]", "steps.0.arguments must be a JSON object"),
])
def test_plan_rejects_missing_malformed_and_non_object_arguments(tmp_path, arguments, message):
    step_data = {"step_id": "sum", "description": "Add", "tool": "calculator"}
    if arguments is not None:
        step_data["arguments"] = arguments
    raw = json.dumps({"steps": [step_data]})
    nodes, _ = node_set(tmp_path, raw)
    state = WorkflowState(workflow_id="w1", objective="Add values").model_dump(mode="json")

    updated = nodes.plan(state)

    assert updated["plan"] == []
    assert updated["error"] == f"Gemini planning response validation failed: {message}."


def test_plan_rejects_valid_json_with_invalid_model_fields(tmp_path):
    raw = json.dumps({"steps": [{"step_id": "bad", "description": "Run", "tool": "shell", "arguments": {}}]})
    nodes, _ = node_set(tmp_path, raw)
    state = WorkflowState(workflow_id="w1", objective="Do work").model_dump(mode="json")

    updated = nodes.plan(state)

    assert updated["error"].startswith("Gemini planning response failed Pydantic validation:")
    assert "tool" in updated["error"]


def test_malformed_model_plan_sets_stage_specific_error(tmp_path):
    nodes, _ = node_set(tmp_path, '{"steps":[{"tool":"shell"}]}')
    state = WorkflowState(workflow_id="w1", objective="Do work").model_dump(mode="json")
    updated = nodes.plan(state)
    assert updated["error"].startswith("Gemini planning response validation failed:")
    assert "arguments is required" in updated["error"]


def test_execute_node_records_result_and_advances_state(tmp_path):
    nodes, _ = node_set(tmp_path)
    state = WorkflowState(workflow_id="w1", objective="Calculate", plan=[
        {"step_id": "sum", "description": "Add", "tool": "calculator", "arguments": {"operation": "add", "a": 4, "b": 5}}
    ]).model_dump(mode="json")
    updated = nodes.execute(state)
    assert updated["completed_steps"] == ["sum"]
    assert updated["current_step"] == 1
    assert updated["execution_steps"] == 1
    assert updated["execution_history"][-1]["status"] == "completed"


def test_evaluation_node_routes_incomplete_work_to_replan(tmp_path):
    nodes, _ = node_set(tmp_path, json.dumps({"complete": False, "reason": "Need another step."}))
    state = WorkflowState(workflow_id="w1", objective="Do work", plan=[
        {"step_id": "s1", "description": "Done", "tool": "summarize", "arguments": {"text": "done"}}
    ], current_step=1, completed_steps=["s1"]).model_dump(mode="json")
    updated = nodes.evaluate(state)
    assert updated["replan_requested"] is True
    assert updated["error"] == "Need another step."


def test_day9_memory_adapter_reads_existing_schema_read_only(tmp_path):
    from state import PlanStep

    day9_db = tmp_path / "day9.sqlite3"
    with sqlite3.connect(day9_db) as connection:
        connection.execute("CREATE TABLE memories(id INTEGER PRIMARY KEY, key TEXT, fact TEXT, updated_at TEXT)")
        connection.execute("INSERT INTO memories(key,fact,updated_at) VALUES(?,?,?)", ("active_project", "Cedar Workshop", "now"))
    tools = LocalTools(tmp_path / "docs", tmp_path / "day11.sqlite3", day9_db)
    state = WorkflowState(workflow_id="w1", objective="Find my project")
    result = tools.execute(PlanStep(step_id="lookup", description="Find memory", tool="memory_search", arguments={"query": "active project"}), state)
    assert "Cedar Workshop" in result
    with sqlite3.connect(day9_db) as connection:
        assert connection.execute("SELECT count(*) FROM memories").fetchone()[0] == 1

