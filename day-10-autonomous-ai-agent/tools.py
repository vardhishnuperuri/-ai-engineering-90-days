"""Validated implementations for the agent's explicit local tool allowlist."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable

from memory import MemoryStore
from models import AgentState, PlannedTask, ToolResult


class ToolError(ValueError):
    """Expected tool argument or execution failure."""


def _keys(arguments: Any, expected: set[str]) -> dict:
    if not isinstance(arguments, dict) or set(arguments) != expected:
        raise ToolError("Tool arguments do not match the required fields.")
    return arguments


def calculate(arguments: Any) -> str:
    args = _keys(arguments, {"operation", "a", "b"})
    operation, a, b = args["operation"], args["a"], args["b"]
    if not isinstance(operation, str) or operation not in {"add", "subtract", "multiply", "divide"}:
        raise ToolError("Calculator operation is unsupported.")
    if type(a) not in (int, float) or type(b) not in (int, float) or not math.isfinite(a) or not math.isfinite(b):
        raise ToolError("Calculator inputs must be finite numbers.")
    if operation == "divide" and b == 0:
        raise ToolError("Cannot divide by zero.")
    result = {"add": lambda: a + b, "subtract": lambda: a - b, "multiply": lambda: a * b, "divide": lambda: a / b}[operation]()
    if isinstance(result, float) and not math.isfinite(result):
        raise ToolError("Calculator result is outside the supported range.")
    return str(result)


def document_search(arguments: Any, documents_dir: Path) -> str:
    args = _keys(arguments, {"query", "filename"})
    query, filename = args["query"], args["filename"]
    if not isinstance(query, str) or not query.strip() or (filename is not None and not isinstance(filename, str)):
        raise ToolError("Document search requires a query and an optional text filename.")
    root = documents_dir.resolve()
    files = [root / filename] if filename else sorted(root.glob("*.txt"))
    terms = [term.casefold() for term in re.findall(r"\w+", query)]
    if not terms:
        raise ToolError("Document query has no searchable terms.")
    hits = []
    for path in files:
        resolved = path.resolve()
        if resolved.parent != root or resolved.suffix.casefold() != ".txt":
            raise ToolError("Search is restricted to .txt files inside the local documents folder.")
        if not resolved.is_file():
            continue
        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        for line_number, line in enumerate(lines, 1):
            if all(term in line.casefold() for term in terms):
                hits.append(f"{resolved.name}:{line_number}: {line.strip()[:500]}")
                if len(hits) >= 10:
                    break
        if len(hits) >= 10:
            break
    return "\n".join(hits) if hits else "No matching local document text was found."


def summarize(arguments: Any) -> str:
    args = _keys(arguments, {"text"})
    text = args["text"]
    if not isinstance(text, str):
        raise ToolError("Summarizer input must be text.")
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
    result = " ".join(sentences[:3])[:1000]
    return result or "There is no text to summarize."


def run_tool(task: PlannedTask, state: AgentState, memories: MemoryStore, documents_dir: Path,
             approve_memory_save: Callable[[str, str], bool] | None) -> ToolResult:
    try:
        args = task.arguments
        if task.tool == "calculator":
            output = calculate(args)
        elif task.tool == "document_search":
            output = document_search(args, documents_dir)
        elif task.tool == "summarizer":
            output = summarize(args)
        elif task.tool == "memory_search":
            values = _keys(args, {"query"})
            if not isinstance(values["query"], str):
                raise ToolError("Memory search query must be text.")
            found = memories.search(values["query"])
            output = "\n".join(f"[{item.id}] {item.key}: {item.fact}" for item in found) if found else "No relevant saved memories were found."
        elif task.tool == "memory_save":
            values = _keys(args, {"key", "fact"})
            key, fact = values["key"], values["fact"]
            if not isinstance(key, str) or not isinstance(fact, str):
                raise ToolError("Memory save key and fact must be text.")
            if approve_memory_save is None or not approve_memory_save(key, fact):
                return ToolResult(success=False, error="Memory save was not approved by the user.")
            record = memories.save(key, fact)
            output = f"Saved memory [{record.id}] {record.key}: {record.fact}"
        elif task.tool == "task_status":
            values = _keys(args, {"task_id"})
            task_id = values["task_id"]
            if task_id is not None and not isinstance(task_id, str):
                raise ToolError("Task ID must be text or null.")
            selected = state.tasks if task_id is None else [item for item in state.tasks if item.task_id == task_id]
            output = "\n".join(f"{item.task_id}: {item.status}; {item.result or '(no result)'}" for item in selected)
            if not output:
                output = "No matching task is present in the current execution state."
        else:
            raise ToolError("Unknown tool requested.")
        return ToolResult(success=True, output=output[:2000])
    except (ToolError, ValueError, OSError, ArithmeticError) as error:
        return ToolResult(success=False, error=str(error)[:300])
    except Exception:
        return ToolResult(success=False, error="Local tool failed safely.")
