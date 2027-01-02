"""Small, deterministic local tools available to the Day 8 agent."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from schemas import AgentState, ToolName


class ToolError(ValueError):
    """A safe, expected tool validation or execution error."""


def _exact_keys(arguments: Any, expected: set[str]) -> dict[str, Any]:
    if not isinstance(arguments, dict) or set(arguments) != expected:
        raise ToolError("Tool arguments did not match the required fields.")
    return arguments


def calculate(arguments: Any) -> str:
    args = _exact_keys(arguments, {"operation", "a", "b"})
    operation, a, b = args["operation"], args["a"], args["b"]
    if not isinstance(operation, str) or operation not in {"add", "subtract", "multiply", "divide"}:
        raise ToolError("Calculator operation is not supported.")
    if type(a) not in (int, float) or type(b) not in (int, float):
        raise ToolError("Calculator inputs must be numbers.")
    if not math.isfinite(a) or not math.isfinite(b):
        raise ToolError("Calculator inputs must be finite numbers.")
    if operation == "divide" and b == 0:
        raise ToolError("Cannot divide by zero.")
    result = {
        "add": lambda: a + b,
        "subtract": lambda: a - b,
        "multiply": lambda: a * b,
        "divide": lambda: a / b,
    }[operation]()
    if isinstance(result, float) and not math.isfinite(result):
        raise ToolError("Calculator result is outside the supported range.")
    return str(result)


def search_text(arguments: Any, knowledge_dir: Path) -> str:
    args = _exact_keys(arguments, {"query", "filename"})
    query, filename = args["query"], args["filename"]
    if not isinstance(query, str) or not query.strip():
        raise ToolError("Text search requires a nonempty query.")
    if filename is not None and not isinstance(filename, str):
        raise ToolError("Search filename must be text or null.")
    root = knowledge_dir.resolve()
    candidates = [root / filename] if filename else sorted(root.glob("*.txt"))
    hits: list[str] = []
    terms = [term.casefold() for term in re.findall(r"\w+", query)]
    if not terms:
        raise ToolError("Text search query contains no searchable words.")
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.parent != root or resolved.suffix.casefold() != ".txt":
            raise ToolError("Text search only supports .txt files inside the knowledge directory.")
        if not resolved.is_file():
            continue
        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        for line_number, line in enumerate(lines, start=1):
            folded = line.casefold()
            if all(term in folded for term in terms):
                hits.append(f"{resolved.name}:{line_number}: {line.strip()[:500]}")
                if len(hits) >= 10:
                    break
        if len(hits) >= 10:
            break
    return "\n".join(hits) if hits else "No matching text was found."


def summarize(arguments: Any) -> str:
    args = _exact_keys(arguments, {"text"})
    text = args["text"]
    if not isinstance(text, str):
        raise ToolError("Summarizer text must be a string.")
    text = text.strip()
    if not text:
        return "There is no text to summarize."
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    summary = " ".join(sentences[:3])
    return summary[:1000] + ("…" if len(summary) > 1000 else "")


def task_status(arguments: Any, state: AgentState) -> str:
    args = _exact_keys(arguments, {"task_id"})
    task_id = args["task_id"]
    if task_id is not None and not isinstance(task_id, str):
        raise ToolError("Task ID must be text or null.")
    tasks = state.tasks if task_id is None else [task for task in state.tasks if task.task_id == task_id]
    if not tasks:
        return f"No task named {task_id!r} is present in the plan."
    return "\n".join(f"{task.task_id}: {task.status}; attempts={task.attempts}; result={task.result or '(none)'}" for task in tasks)


def execute_tool(name: ToolName, arguments: Any, *, state: AgentState, knowledge_dir: Path) -> str:
    """Dispatch only the four explicitly supported tool names."""
    if name == "calculator":
        return calculate(arguments)
    if name == "text_search":
        return search_text(arguments, knowledge_dir)
    if name == "summarizer":
        return summarize(arguments)
    if name == "task_status":
        return task_status(arguments, state)
    raise ToolError("Unknown tool requested.")
