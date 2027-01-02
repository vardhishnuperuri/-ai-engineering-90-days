from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from checkpointer import list_workflows, open_checkpointer
from graph import build_graph
from state import WorkflowState
from tools import LocalTools


class FakeModels:
    def __init__(self, *texts):
        self.texts = list(texts)

    def generate_content(self, **_kwargs):
        value = self.texts.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(text=value)


def plan(text):
    return json.dumps({"steps": [{"step_id": "sum", "description": "Add numbers", "tool": "calculator",
                                  "arguments": json.dumps({"operation": "add", "a": 10, "b": 5})}]})


def test_sqlite_checkpoint_survives_saver_and_graph_restart(tmp_path):
    db_path = tmp_path / "checkpoints.sqlite3"
    thread_id = "resume-test-thread"
    tools_path = tmp_path / "workflow-memory.sqlite3"
    with open_checkpointer(db_path) as saver:
        graph = build_graph(saver, SimpleNamespace(models=FakeModels(plan(""), json.dumps({"complete": True, "reason": "done"}), "Done.")), "fake", LocalTools(tmp_path / "docs", tools_path))
        initial = WorkflowState(workflow_id=thread_id, objective="Add ten and five").model_dump(mode="json")
        graph.invoke(initial, {"configurable": {"thread_id": thread_id}}, durability="sync")
    with open_checkpointer(db_path) as saver:
        graph = build_graph(saver, SimpleNamespace(models=FakeModels()), "fake", LocalTools(tmp_path / "docs", tools_path))
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        assert snapshot.values["objective_complete"] is True
        assert snapshot.values["completed_steps"] == ["sum"]
        rows = list_workflows(saver)
        assert any(row["workflow_id"] == thread_id for row in rows)

