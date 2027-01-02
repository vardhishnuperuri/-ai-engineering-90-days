"""Offline tests for the autonomous planning and execution lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import errors

import executor as executor_module
from agent import AutonomousAgent
from memory import MemoryStore
from models import ExecutionPlan
from planner import PLAN_RESPONSE_SCHEMA
from tools import calculate, document_search

HERE = Path(__file__).resolve().parent


def task(task_id, tool, arguments, description=None):
    return {"task_id": task_id, "description": description or f"Do {task_id}", "tool": tool, "arguments": arguments}


def plan(*tasks, objective="Prepare the result"):
    return json.dumps({"objective": objective, "tasks": list(tasks)})


def evaluation(complete, reason="The objective is complete."):
    return json.dumps({"complete": complete, "reason": reason})


class FakeModels:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected Gemini call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(text=response)


def agent_for(tmp_path, *responses, **kwargs):
    models = FakeModels(*responses)
    client = SimpleNamespace(models=models)
    memory = MemoryStore(tmp_path / "memory.sqlite3")
    return AutonomousAgent(client, "mock-model", memory, HERE / "documents", **kwargs), models, memory


def test_objective_understanding_and_structured_plan_generation(tmp_path):
    agent, models, _ = agent_for(
        tmp_path,
        plan(task("calc", "calculator", {"operation": "multiply", "a": 6, "b": 7})),
        evaluation(True),
        "The result is 42.",
    )
    result = agent.run("Calculate six times seven")
    assert result.state.objective == "Calculate six times seven"
    assert result.state.tasks[0].tool == "calculator"
    assert models.calls[0]["config"]["response_json_schema"] == PLAN_RESPONSE_SCHEMA
    assert PLAN_RESPONSE_SCHEMA["properties"]["tasks"]["items"]["properties"]["arguments"]["type"] == "string"
    assert "Calculate six times seven" in models.calls[0]["contents"]


def test_memory_retrieval_is_included_in_planner_context(tmp_path):
    agent, models, memory = agent_for(
        tmp_path,
        plan(task("status", "task_status", {"task_id": None})),
        evaluation(True),
        "Your project is called Cedar.",
    )
    memory.save("active project", "Cedar")
    agent.run("Check my active project status")
    assert "active_project: Cedar" in models.calls[0]["contents"]
    assert "active_project: Cedar" in models.calls[2]["contents"]


def test_tool_selection_and_sequential_result_observation(tmp_path):
    agent, models, _ = agent_for(
        tmp_path,
        plan(
            task("search", "document_search", {"query": "Lantern Festival", "filename": "sample_guide.txt"}),
            task("summary", "summarizer", {"text": "${search}"}),
        ),
        evaluation(True),
        "The guide says the festival is in October.",
    )
    result = agent.run("Find and summarize the festival date")
    assert [item.tool for item in result.state.tasks] == ["document_search", "summarizer"]
    assert [item.status for item in result.state.tasks] == ["completed", "completed"]
    assert "October" in result.state.tasks[1].result
    assert result.state.execution_steps == 2
    assert "Lantern Festival" in models.calls[1]["contents"]


def test_tool_result_is_observed_in_state_and_evaluator_context(tmp_path):
    agent, models, _ = agent_for(
        tmp_path,
        plan(task("sum", "calculator", {"operation": "add", "a": 20, "b": 22})),
        evaluation(True),
        "The total is 42.",
    )
    result = agent.run("Add 20 and 22")
    assert result.state.tasks[0].result == "42"
    assert '"result": "42"' in models.calls[1]["contents"]
    assert result.state.objective_complete is True


def test_failure_replans_and_executes_recovery_task(tmp_path, monkeypatch):
    calls = []

    def execute(task_obj, state, results):
        calls.append(task_obj.task_id)
        if task_obj.task_id == "broken":
            return SimpleNamespace(success=False, output="", error="source unavailable")
        return SimpleNamespace(success=True, output="recovered answer", error="")

    monkeypatch.setattr(executor_module, "run_tool", lambda task_obj, state, memory, docs, approval: execute(task_obj, state, {}))
    agent, models, _ = agent_for(
        tmp_path,
        plan(task("broken", "document_search", {"query": "x", "filename": None})),
        plan(task("recover", "summarizer", {"text": "Recovered evidence."})),
        evaluation(True),
        "The recovery step completed the objective.",
    )
    result = agent.run("Find the requested information")
    assert calls == ["broken", "broken", "broken", "recover"]
    assert result.state.replans == 1
    assert result.state.tasks[0].status == "failed"
    assert result.state.tasks[1].result == "recovered answer"
    assert any(event.status == "replanned" for event in result.state.history)
    assert len(models.calls) == 4


def test_retry_limit_is_two_retries_three_attempts_total(tmp_path, monkeypatch):
    attempts = []
    monkeypatch.setattr(executor_module, "run_tool", lambda *args: (attempts.append(1) or SimpleNamespace(success=False, output="", error="tool failed")))
    agent, _, _ = agent_for(
        tmp_path,
        plan(task("fails", "calculator", {"operation": "add", "a": 1, "b": 2})),
        evaluation(False, "The calculation failed."),
        "The objective could not be completed.",
        max_replans=0,
    )
    result = agent.run("Try a calculation")
    assert len(attempts) == 3
    assert result.state.tasks[0].attempts == 3
    assert result.state.tasks[0].status == "failed"


def test_execution_limit_stops_at_ten_steps_and_marks_unrun_tasks(tmp_path):
    tasks = [task(f"calc{i}", "calculator", {"operation": "add", "a": i, "b": 1}) for i in range(12)]
    agent, _, _ = agent_for(
        tmp_path,
        plan(*tasks),
        evaluation(False, "Some steps remain."),
        "The objective remains incomplete because the step limit was reached.",
        max_replans=0,
    )
    result = agent.run("Run a dozen calculations")
    assert result.state.execution_steps == 10
    assert sum(item.status == "completed" for item in result.state.tasks) == 10
    assert all(item.status == "not_run" for item in result.state.tasks[10:])
    assert result.state.step_limit_reached is True


def test_completion_evaluation_controls_final_completion_state(tmp_path):
    agent, models, _ = agent_for(
        tmp_path,
        plan(task("one", "calculator", {"operation": "add", "a": 1, "b": 1})),
        evaluation(False, "The request requires another step."),
        plan(task("two", "summarizer", {"text": "One more result."})),
        evaluation(True, "The available evidence now satisfies the objective."),
        "The objective is complete.",
    )
    result = agent.run("Complete a two-part task")
    assert result.state.objective_complete is True
    assert result.state.replans == 1
    assert len(models.calls) == 5


def test_memory_save_requires_explicit_approval(tmp_path):
    approvals = []
    agent, _, memory = agent_for(
        tmp_path,
        plan(task("save", "memory_save", {"key": "active project", "fact": "Cedar"})),
        evaluation(False, "No memory was saved."),
        "The memory save was declined.",
        approve_memory_save=lambda key, fact: (approvals.append((key, fact)) or False),
        max_replans=2,
    )
    result = agent.run("Remember that my active project is Cedar")
    assert approvals == [("active project", "Cedar")]
    assert memory.search("Cedar") == []
    assert result.state.objective_complete is False
    assert "not approved" in result.state.completion_reason


def test_approved_memory_save_is_persisted(tmp_path):
    agent, _, memory = agent_for(
        tmp_path,
        plan(task("save", "memory_save", {"key": "active project", "fact": "Cedar"})),
        evaluation(True),
        "Saved the project memory.",
        approve_memory_save=lambda _key, _fact: True,
    )
    result = agent.run("Remember my project")
    assert len(memory.search("Cedar")) == 1
    assert result.state.tasks[0].status == "completed"


def test_invalid_plan_and_gemini_failure_are_safe(tmp_path):
    invalid, _, _ = agent_for(tmp_path / "invalid", '{"objective":"x","tasks":[{"task_id":"x","description":"bad","tool":"shell","arguments":{}}]}', "fallback")
    invalid_result = invalid.run("Do unsafe work")
    assert "tasks.0.tool (literal_error)" in invalid_result.state.completion_reason
    assert "shell" not in invalid_result.answer

    failed, _, _ = agent_for(tmp_path / "failed", RuntimeError("private provider payload"), "fallback")
    failed_result = failed.run("Do work")
    assert "private provider payload" not in failed_result.answer
    assert failed_result.state.objective_complete is False


def test_provider_planning_error_reports_stage_and_http_status_only(tmp_path):
    provider_error = errors.APIError(400, {"error": {"status": "INVALID_ARGUMENT", "message": "private key material"}})
    agent, _, _ = agent_for(tmp_path, provider_error, "Safe incomplete response")
    result = agent.run("Find the festival date")
    assert "Gemini planning failed (HTTP 400 INVALID_ARGUMENT)" in result.error
    assert "private key material" not in result.error
    assert "Gemini planning failed (HTTP 400 INVALID_ARGUMENT)" in result.state.completion_reason


def test_provider_schema_constraint_error_is_reported_without_raw_payload(tmp_path):
    provider_error = errors.APIError(
        400,
        {"error": {"status": "INVALID_ARGUMENT", "message": "The specified schema produces a constraint that has too many states."}},
    )
    agent, _, _ = agent_for(tmp_path, provider_error, "Safe incomplete response")
    result = agent.run("Find the festival date")
    assert "schema produces a constraint that has too many states" in result.error
    assert result.state.completion_reason == result.error


def test_memory_retrieval_failure_is_distinguished_from_planning(tmp_path, monkeypatch):
    agent, models, memory = agent_for(tmp_path, "unused", "fallback")

    def fail_search(_query):
        from memory import MemoryError
        raise MemoryError("Could not retrieve valid memories from SQLite.")

    monkeypatch.setattr(memory, "search", fail_search)
    result = agent.run("Find the festival date")
    assert result.error == "Could not retrieve valid memories from SQLite."
    assert result.state.completion_reason == result.error
    assert models.calls[0]["config"].get("response_json_schema") is None


def test_final_response_failure_is_reported_incomplete(tmp_path):
    agent, _, _ = agent_for(
        tmp_path,
        plan(task("one", "calculator", {"operation": "add", "a": 1, "b": 1})),
        evaluation(False, "Evidence is insufficient."),
        RuntimeError("provider request metadata"),
        max_replans=0,
    )
    result = agent.run("Do a task")
    assert "Gemini final response generation failed (RuntimeError)" in result.error
    assert result.answer.startswith("Objective incomplete.")
    assert "provider request metadata" not in result.answer


def test_tool_argument_validation_and_document_search(tmp_path):
    assert calculate({"operation": "multiply", "a": 7, "b": 6}) == "42"
    with pytest.raises(ValueError):
        calculate({"operation": "divide", "a": 1, "b": 0})
    document = tmp_path / "info.txt"
    document.write_text("Lantern Festival is in October.", encoding="utf-8")
    found = document_search({"query": "Lantern Festival", "filename": None}, tmp_path)
    assert "info.txt:1" in found


def test_execution_history_is_persisted(tmp_path):
    agent, _, memory = agent_for(
        tmp_path,
        plan(task("calc", "calculator", {"operation": "add", "a": 4, "b": 5})),
        evaluation(True),
        "The total is 9.",
    )
    agent.run("Add four and five")
    with memory._connect() as connection:
        row = connection.execute("SELECT objective, state_json, answer FROM run_history").fetchone()
    assert row[0] == "Add four and five"
    assert '"execution_steps":1' in row[1]
    assert row[2] == "The total is 9."


def test_plan_rejects_duplicate_ids_and_forward_references():
    with pytest.raises(ValueError):
        ExecutionPlan.model_validate_json(plan(
            task("same", "calculator", {"operation": "add", "a": 1, "b": 2}),
            task("same", "summarizer", {"text": "duplicate"}),
        ))
    with pytest.raises(ValueError):
        ExecutionPlan.model_validate_json(plan(
            task("first", "summarizer", {"text": "${later}"}),
            task("later", "calculator", {"operation": "add", "a": 1, "b": 1}),
        ))


def test_plan_validation_parses_compact_json_encoded_tool_arguments():
    generated = json.dumps({
        "objective": "Add values",
        "tasks": [{"task_id": "sum", "description": "Add values", "tool": "calculator",
                   "arguments": "{\"operation\":\"add\",\"a\":2,\"b\":3}"}],
    })
    parsed = ExecutionPlan.model_validate_json(generated)
    assert parsed.tasks[0].arguments == {"operation": "add", "a": 2, "b": 3}


def test_plan_accepts_readable_task_ids_and_resolves_them(tmp_path):
    agent, _, _ = agent_for(
        tmp_path,
        plan(
            task("Search step 1", "document_search", {"query": "Lantern Festival", "filename": "sample_guide.txt"}),
            task("Summary step 2", "summarizer", {"text": "${Search step 1}"}),
        ),
        evaluation(True),
        "The guide says the festival is in October.",
    )
    result = agent.run("Find and summarize the festival")
    assert result.state.tasks[0].task_id == "Search step 1"
    assert "October" in result.state.tasks[1].result

