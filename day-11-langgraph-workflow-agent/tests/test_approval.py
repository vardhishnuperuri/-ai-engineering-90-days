from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

from langgraph.types import Command

from graph import build_graph
from state import WorkflowState
from checkpointer import open_checkpointer
from tools import LocalTools


class FakeModels:
    def __init__(self, *texts):
        self.texts = list(texts)

    def generate_content(self, **_kwargs):
        text = self.texts.pop(0)
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(text=text)


def save_plan():
    step = {"step_id": "save note", "description": "Save a workflow note", "tool": "memory_save",
            "arguments": json.dumps({"key": "project", "fact": "Cedar Workshop"})}
    return json.dumps({"steps": [step]})


def start_interrupted(db_path, tools_path, thread_id):
    saver_context = open_checkpointer(db_path)
    saver = saver_context.__enter__()
    tools = LocalTools(tools_path.parent / "docs", tools_path)
    graph = build_graph(saver, SimpleNamespace(models=FakeModels(save_plan())), "fake", tools)
    initial = WorkflowState(workflow_id=thread_id, objective="Save this project note").model_dump(mode="json")
    result = graph.invoke(initial, {"configurable": {"thread_id": thread_id}}, durability="sync")
    return saver_context, saver, tools, result


def test_approval_interrupt_persists_and_resume_after_restart_runs_once(tmp_path):
    checkpoint_db = tmp_path / "checkpoint.sqlite3"
    memory_db = tmp_path / "memory.sqlite3"
    thread_id = "approval-restart"
    context, _saver, _tools, result = start_interrupted(checkpoint_db, memory_db, thread_id)
    assert result["__interrupt__"]
    assert result["approval_status"] == "pending"
    assert result["execution_steps"] == 0
    context.__exit__(None, None, None)

    with open_checkpointer(checkpoint_db) as saver:
        tools = LocalTools(tmp_path / "docs", memory_db)
        graph = build_graph(saver, SimpleNamespace(models=FakeModels(json.dumps({"complete": True, "reason": "memory saved"}), "Saved the project note.")), "fake", tools)
        resumed = graph.invoke(Command(resume={"approved": True, "reason": "approved by test"}),
                               {"configurable": {"thread_id": thread_id}}, durability="sync")
        assert resumed["completed_steps"] == ["save note"]
        assert resumed["execution_steps"] == 1
        assert resumed["objective_complete"] is True
    with sqlite3.connect(memory_db) as connection:
        assert connection.execute("SELECT count(*) FROM memories WHERE key = ?", ("project",)).fetchone()[0] == 1


def test_rejection_resumes_graph_without_executing_action(tmp_path):
    checkpoint_db = tmp_path / "checkpoint.sqlite3"
    memory_db = tmp_path / "memory.sqlite3"
    thread_id = "approval-reject"
    context, _, _, result = start_interrupted(checkpoint_db, memory_db, thread_id)
    assert result["__interrupt__"]
    context.__exit__(None, None, None)
    with open_checkpointer(checkpoint_db) as saver:
        graph = build_graph(saver, SimpleNamespace(models=FakeModels()), "fake", LocalTools(tmp_path / "docs", memory_db))
        resumed = graph.invoke(Command(resume={"approved": False, "reason": "not approved"}),
                               {"configurable": {"thread_id": thread_id}}, durability="sync")
        assert resumed["approval_status"] == "rejected"
        assert resumed["completed_steps"] == []
        assert resumed["execution_steps"] == 0
        assert resumed["final_result"] == "Workflow stopped: the sensitive action was rejected."


def test_resume_does_not_repeat_a_step_completed_before_approval(tmp_path):
    checkpoint_db = tmp_path / "checkpoint.sqlite3"
    memory_db = tmp_path / "memory.sqlite3"
    thread_id = "approval-after-calculation"
    calls = []

    class CountingTools(LocalTools):
        def execute(self, step, state):
            calls.append(step.step_id)
            return super().execute(step, state)

    plan = json.dumps({"steps": [
        {"step_id": "calculate", "description": "Calculate", "tool": "calculator",
         "arguments": json.dumps({"operation": "add", "a": 1, "b": 2})},
        {"step_id": "save note", "description": "Save note", "tool": "memory_save",
         "arguments": json.dumps({"key": "project", "fact": "Cedar Workshop"})},
    ]})
    with open_checkpointer(checkpoint_db) as saver:
        tools = CountingTools(tmp_path / "docs", memory_db)
        graph = build_graph(saver, SimpleNamespace(models=FakeModels(plan)), "fake", tools)
        initial = WorkflowState(workflow_id=thread_id, objective="Calculate then save the note").model_dump(mode="json")
        paused = graph.invoke(initial, {"configurable": {"thread_id": thread_id}}, durability="sync")
        assert paused["__interrupt__"]
        assert paused["completed_steps"] == ["calculate"]
    with open_checkpointer(checkpoint_db) as saver:
        tools = CountingTools(tmp_path / "docs", memory_db)
        graph = build_graph(saver, SimpleNamespace(models=FakeModels(json.dumps({"complete": True, "reason": "Done."}), "Finished.")), "fake", tools)
        resumed = graph.invoke(Command(resume={"approved": True, "reason": "approved"}),
                               {"configurable": {"thread_id": thread_id}}, durability="sync")
    assert calls == ["calculate", "save note"]
    assert resumed["completed_steps"] == ["calculate", "save note"]
    assert resumed["execution_steps"] == 2

