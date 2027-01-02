"""Sequential one-task executor with explicit tool dispatch and observation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from memory import MemoryStore
from models import AgentState, PlannedTask, ToolResult
from tools import run_tool


def _resolve(value, results: dict[str, str]):
    if isinstance(value, str):
        exact = re.fullmatch(r"\$\{([^}]{1,80})\}", value)
        if exact:
            return results.get(exact.group(1), "")
        return re.sub(r"\$\{([^}]{1,80})\}", lambda match: results.get(match.group(1), ""), value)
    if isinstance(value, list):
        return [_resolve(item, results) for item in value]
    if isinstance(value, dict):
        return {key: _resolve(item, results) for key, item in value.items()}
    return value


class Executor:
    def __init__(self, memory: MemoryStore, documents_dir: str | Path,
                 approve_memory_save: Callable[[str, str], bool] | None = None):
        self.memory = memory
        self.documents_dir = Path(documents_dir)
        self.approve_memory_save = approve_memory_save

    def execute(self, task: PlannedTask, state: AgentState, results: dict[str, str]) -> ToolResult:
        resolved = task.model_copy(update={"arguments": _resolve(task.arguments, results)})
        return run_tool(resolved, state, self.memory, self.documents_dir, self.approve_memory_save)
