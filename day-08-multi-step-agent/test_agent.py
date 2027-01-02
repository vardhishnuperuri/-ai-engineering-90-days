"""Offline tests for planning, bounded execution, and result generation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent as agent_module
from agent import MultiStepAgent
from schemas import ExecutionPlan
from tools import ToolError, calculate, search_text, summarize, task_status

HERE = Path(__file__).resolve().parent


def response(text: str):
    return SimpleNamespace(text=text)


def task(task_id: str, tool: str, arguments: dict, description: str | None = None) -> dict:
    return {
        "task_id": task_id,
        "description": description or f"Run {task_id}",
        "tool": tool,
        "arguments": arguments,
    }


def plan_json(*tasks: dict, objective: str = "Do a short analysis") -> str:
    return json.dumps({"objective": objective, "tasks": list(tasks)})


class FakeModels:
    def __init__(self, *texts: str):
        self.texts = list(texts)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if not self.texts:
            raise AssertionError("Unexpected Gemini call")
        value = self.texts.pop(0)
        if isinstance(value, Exception):
            raise value
        return response(value)


def make_agent(*texts: str, **kwargs) -> tuple[MultiStepAgent, FakeModels]:
    models = FakeModels(*texts)
    return MultiStepAgent(SimpleNamespace(models=models), "mock-model", HERE / "knowledge", **kwargs), models


def test_task_planning_uses_structured_gemini_response():
    plan = plan_json(task("sum", "calculator", {"operation": "add", "a": 4, "b": 6}))
    agent, models = make_agent(plan, "The total is 10.")
    result = agent.run("Do a short analysis")
    assert result.state.tasks[0].task_id == "sum"
    assert models.calls[0]["config"]["response_mime_type"] == "application/json"
    assert "response_json_schema" in models.calls[0]["config"]


def test_invalid_plan_is_handled_without_exposing_raw_response():
    agent, _ = make_agent('{"tasks": [{"tool": "shell", "arguments": {}}]}')
    result = agent.run("Do a thing")
    assert result.error == "Gemini or plan failure"
    assert "planning or response generation failed" in result.answer
    assert "shell" not in result.answer


def test_tool_selection_dispatches_supported_calculator():
    agent, _ = make_agent(
        plan_json(task("multiply", "calculator", {"operation": "multiply", "a": 7, "b": 8})),
        "The calculation is 56.",
    )
    result = agent.run("Multiply seven by eight")
    assert result.state.tasks[0].tool == "calculator"
    assert result.state.tasks[0].result == "56"
    assert result.state.tasks[0].status == "completed"


def test_sequential_execution_substitutes_previous_result():
    plan = plan_json(
        task("find", "text_search", {"query": "Lantern Planning", "filename": "sample_guide.txt"}),
        task("brief", "summarizer", {"text": "${find}"}),
    )
    agent, _ = make_agent(plan, "The guide mentions Lantern Planning Day.")
    result = agent.run("Find and summarize event details")
    assert [item.status for item in result.state.tasks] == ["completed", "completed"]
    assert "Lantern Planning Day" in result.state.tasks[1].result
    assert result.state.execution_steps == 2


def test_state_tracks_attempts_and_execution_history():
    agent, _ = make_agent(
        plan_json(task("add", "calculator", {"operation": "add", "a": 1, "b": 2})),
        "Done.",
    )
    state = agent.run("Add one and two").state
    assert state.tasks[0].attempts == 1
    assert state.tasks[0].status == "completed"
    assert [event.status for event in state.history] == ["started", "completed"]


def test_tool_failure_retries_twice_then_marks_failed(monkeypatch):
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise ToolError("temporary local failure")

    monkeypatch.setattr(agent_module, "execute_tool", fail)
    agent, _ = make_agent(
        plan_json(task("search", "text_search", {"query": "event", "filename": None})),
        "Search could not be completed.",
    )
    result = agent.run("Find the event")
    assert len(calls) == 3
    assert result.state.tasks[0].status == "failed"
    assert result.state.tasks[0].attempts == 3
    assert [event.status for event in result.state.history].count("retrying") == 2


def test_successful_retry_completes_task(monkeypatch):
    calls = []

    def fail_once(name, arguments, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ToolError("try again")
        return "recovered"

    monkeypatch.setattr(agent_module, "execute_tool", fail_once)
    agent, _ = make_agent(
        plan_json(task("lookup", "text_search", {"query": "event", "filename": None})),
        "Recovered after a retry.",
    )
    result = agent.run("Find the event")
    assert result.state.tasks[0].status == "completed"
    assert result.state.tasks[0].attempts == 2
    assert result.state.tasks[0].result == "recovered"


def test_execution_stops_after_ten_attempts():
    tasks = [task(f"t{i}", "calculator", {"operation": "add", "a": i, "b": 1}) for i in range(12)]
    agent, _ = make_agent(plan_json(*tasks), "Stopped after the configured limit.")
    result = agent.run("Run many small calculations")
    assert result.state.execution_steps == 10
    assert sum(item.status == "completed" for item in result.state.tasks) == 10
    assert all(item.status == "not_run" for item in result.state.tasks[10:])
    assert result.state.step_limit_reached is True


def test_final_response_receives_execution_results():
    agent, models = make_agent(
        plan_json(task("sum", "calculator", {"operation": "add", "a": 2, "b": 3})),
        "The sum is 5.",
    )
    result = agent.run("Add two and three")
    assert result.answer == "The sum is 5."
    assert '"result": "5"' in models.calls[1]["contents"]


def test_final_generation_failure_returns_safe_message():
    agent, _ = make_agent(
        plan_json(task("sum", "calculator", {"operation": "add", "a": 2, "b": 3})),
        RuntimeError("private SDK request details"),
    )
    result = agent.run("Add two and three")
    assert result.error == "Gemini or plan failure"
    assert "private SDK request details" not in result.answer


def test_plan_rejects_duplicate_or_forward_references():
    with pytest.raises(ValueError):
        ExecutionPlan.model_validate_json(plan_json(
            task("one", "summarizer", {"text": "${later}"}),
            task("later", "calculator", {"operation": "add", "a": 1, "b": 2}),
        ))
    with pytest.raises(ValueError):
        ExecutionPlan.model_validate_json(plan_json(
            task("same", "calculator", {"operation": "add", "a": 1, "b": 2}),
            task("same", "summarizer", {"text": "duplicate"}),
        ))


def test_calculator_validates_arguments_and_division_by_zero():
    assert calculate({"operation": "divide", "a": 12, "b": 3}) == "4.0"
    with pytest.raises(ToolError, match="divide by zero"):
        calculate({"operation": "divide", "a": 1, "b": 0})
    with pytest.raises(ToolError):
        calculate({"operation": "add", "a": True, "b": 1})


def test_text_search_is_local_and_rejects_path_escape(tmp_path):
    (tmp_path / "notes.txt").write_text("Blue crane is a sample bird.", encoding="utf-8")
    assert "notes.txt:1" in search_text({"query": "blue crane", "filename": None}, tmp_path)
    with pytest.raises(ToolError):
        search_text({"query": "blue", "filename": "../outside.txt"}, tmp_path)


def test_summarizer_and_task_status_tools():
    assert summarize({"text": "One. Two. Three. Four."}) == "One. Two. Three."
    plan = ExecutionPlan.model_validate_json(plan_json(task("ready", "calculator", {"operation": "add", "a": 1, "b": 1})))
    from schemas import AgentState, TaskState

    state = AgentState(objective=plan.objective, tasks=[TaskState(task_id="ready", description="Run", tool="calculator", status="completed", result="2")])
    assert "ready: completed" in task_status({"task_id": "ready"}, state)


def test_empty_objective_does_not_call_gemini():
    agent, models = make_agent()
    result = agent.run("  ")
    assert result.error == "empty objective"
    assert not models.calls


def test_step_limit_constructor_is_bounded():
    with pytest.raises(ValueError):
        make_agent(max_steps=11)
