"""SQLite-backed LangGraph checkpoint lifecycle and workflow listing."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from langgraph.checkpoint.sqlite import SqliteSaver


@contextmanager
def open_checkpointer(path: str | Path) -> Iterator[SqliteSaver]:
    database = Path(path)
    database.parent.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(database)) as saver:
        yield saver


def list_workflows(saver: SqliteSaver, limit: int = 500) -> list[dict[str, Any]]:
    if type(limit) is not int or not 1 <= limit <= 5000:
        raise ValueError("Workflow list limit must be between 1 and 5000.")
    latest: dict[str, dict[str, Any]] = {}
    for item in saver.list(None, limit=limit):
        thread_id = str(item.config.get("configurable", {}).get("thread_id", ""))
        if not thread_id or thread_id in latest:
            continue
        values = item.checkpoint.get("channel_values", {})
        latest[thread_id] = {
            "workflow_id": thread_id,
            "objective": str(values.get("objective", ""))[:200],
            "approval_status": values.get("approval_status", "unknown"),
            "current_step": values.get("current_step", 0),
            "completed_steps": len(values.get("completed_steps", [])),
            "complete": bool(values.get("objective_complete", False)),
        }
    return list(latest.values())
