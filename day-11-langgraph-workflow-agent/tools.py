"""Validated local workflow tools and read-only Day 9 memory adapter."""

from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from state import PlanStep, WorkflowState


class ToolFailure(RuntimeError):
    """A failure while running a validated local tool."""


class ToolArgumentError(ToolFailure):
    """A generated argument object that does not satisfy the tool contract."""


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CalculatorArguments(ToolArguments):
    operation: Literal["add", "subtract", "multiply", "divide"]
    a: int | float = Field(allow_inf_nan=False)
    b: int | float = Field(allow_inf_nan=False)


class DocumentSearchArguments(ToolArguments):
    query: str = Field(min_length=1)
    filename: str | None = None


class SummarizeArguments(ToolArguments):
    text: str


class MemorySearchArguments(ToolArguments):
    query: str = Field(min_length=1)


class MemoryFact(ToolArguments):
    key: str = Field(min_length=1, max_length=80)
    fact: str = Field(min_length=1, max_length=600)


# Each schema below is the same Pydantic model used by LocalTools.execute.
TOOL_ARGUMENT_MODELS: dict[str, type[ToolArguments]] = {
    "calculator": CalculatorArguments,
    "document_search": DocumentSearchArguments,
    "summarize": SummarizeArguments,
    "memory_search": MemorySearchArguments,
    "memory_save": MemoryFact,
}

TOOL_DESCRIPTIONS = {
    "calculator": "Perform basic arithmetic. Required: operation (add, subtract, multiply, or divide), a (number), b (number).",
    "document_search": "Search local sample .txt files. Required: query (non-empty string). Optional: filename (string or null); omit it or set null to search all local text files.",
    "summarize": "Summarize text already available to the workflow. Required: text (string). To summarize an earlier step's output, set text to an exact reference such as ${find_guide}.",
    "memory_search": "Search saved Day 9 memories. Required: query (non-empty string).",
    "memory_save": "Save a non-sensitive fact to local memory after user approval. Required: key (string), fact (string).",
}

TOOL_EXAMPLES = {
    "calculator": {"operation": "multiply", "a": 148, "b": 37},
    "document_search": {"query": "Lantern Festival", "filename": "sample_guide.txt"},
    "summarize": {"text": "The workshop guide states that..."},
    "memory_search": {"query": "active project"},
    "memory_save": {"key": "active_project", "fact": "Cedar Workshop"},
}


class LocalTools:
    def __init__(self, documents_dir: str | Path, memory_db: str | Path, day9_memory_db: str | Path | None = None):
        self.documents_dir = Path(documents_dir).resolve()
        self.memory_db = Path(memory_db)
        self.day9_memory_db = Path(day9_memory_db) if day9_memory_db else None
        self.memory_db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.memory_db) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS memories(key TEXT PRIMARY KEY, fact TEXT NOT NULL)")

    @staticmethod
    def planning_contracts() -> list[dict[str, Any]]:
        """Build model-facing contracts from the exact argument models used at dispatch."""
        return [
            {"name": name, "description": TOOL_DESCRIPTIONS[name],
             "arguments_schema": model.model_json_schema(), "example": TOOL_EXAMPLES[name]}
            for name, model in TOOL_ARGUMENT_MODELS.items()
        ]

    @staticmethod
    def _validate_arguments(tool: str, arguments: Any) -> dict[str, Any]:
        model = TOOL_ARGUMENT_MODELS.get(tool)
        if model is None:
            raise ToolFailure("Unknown tool requested.")
        try:
            return model.model_validate(arguments).model_dump(mode="python")
        except ValidationError as error:
            issues = error.errors(include_input=False, include_url=False)
            missing = sorted({str(issue["loc"][0]) for issue in issues if issue["type"] == "missing"})
            extra = sorted({str(issue["loc"][0]) for issue in issues if issue["type"] == "extra_forbidden"})
            invalid = sorted({str(issue["loc"][0]) for issue in issues if issue["type"] not in {"missing", "extra_forbidden"}})
            details = []
            if missing:
                details.append("missing required field(s): " + ", ".join(missing))
            if extra:
                details.append("unexpected field(s): " + ", ".join(extra))
            if invalid:
                details.append("invalid value/type for field(s): " + ", ".join(invalid))
            raise ToolArgumentError(f"{tool} arguments invalid ({'; '.join(details) or 'expected an object matching its schema'}).") from None

    @staticmethod
    def _resolve_references(arguments: dict[str, Any], state: WorkflowState) -> dict[str, Any]:
        completed = {event.step_id: event.detail for event in state.execution_history if event.status == "completed"}
        pattern = re.compile(r"^\$\{([^}]{1,80})\}$")
        resolved = {}
        for key, value in arguments.items():
            if isinstance(value, str):
                match = pattern.fullmatch(value)
                if match:
                    if match.group(1) not in completed:
                        raise ToolArgumentError(f"Tool argument '{key}' references an unfinished or unknown step.")
                    value = completed[match.group(1)]
            resolved[key] = value
        return resolved

    def _search_day9_memory(self, query: str) -> str:
        if self.day9_memory_db is None or not self.day9_memory_db.is_file():
            return "Day 9 memory database is not available."
        terms = {word.casefold() for word in re.findall(r"[a-z0-9]{2,}", query)}
        try:
            uri = self.day9_memory_db.resolve().as_uri() + "?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=2) as connection:
                rows = connection.execute("SELECT key, fact FROM memories").fetchall()
        except sqlite3.Error:
            return "Day 9 memories could not be read safely."
        matches = []
        for key, fact in rows:
            if not isinstance(key, str) or not isinstance(fact, str):
                continue
            if terms & {word.casefold() for word in re.findall(r"[a-z0-9]{2,}", key + " " + fact)}:
                matches.append(f"{key}: {fact}")
        return "\n".join(matches[:5]) or "No relevant Day 9 memories were found."

    def execute(self, step: PlanStep, state: WorkflowState) -> str:
        args = self._validate_arguments(step.tool, self._resolve_references(step.arguments, state))
        if step.tool == "calculator":
            operation, left, right = args["operation"], args["a"], args["b"]
            if not math.isfinite(left) or not math.isfinite(right):
                raise ToolFailure("Calculator inputs must be finite.")
            if operation == "divide" and right == 0:
                raise ToolFailure("Cannot divide by zero.")
            result = {"add": lambda: left + right, "subtract": lambda: left - right,
                      "multiply": lambda: left * right, "divide": lambda: left / right}[operation]()
            return str(result)
        if step.tool == "document_search":
            query, filename = args["query"], args["filename"]
            paths = [self.documents_dir / filename] if filename else sorted(self.documents_dir.glob("*.txt"))
            terms = [word.casefold() for word in re.findall(r"\w+", query)]
            results = []
            for path in paths:
                resolved = path.resolve()
                if resolved.parent != self.documents_dir or resolved.suffix.lower() != ".txt":
                    raise ToolFailure("Search is limited to local .txt files in the sample documents folder.")
                if not resolved.is_file():
                    continue
                try:
                    lines = resolved.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeError):
                    continue
                for number, line in enumerate(lines, 1):
                    # Query terms are a relevance hint, not a conjunctive phrase.
                    # Any matching term keeps useful local evidence in retrieval.
                    if terms and any(term in line.casefold() for term in terms):
                        results.append(f"{resolved.name}:{number}: {line.strip()[:500]}")
                        if len(results) >= 10:
                            break
            return "\n".join(results) if results else "No matching local document text was found."
        if step.tool == "summarize":
            text = args["text"]
            sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
            return " ".join(sentences[:3])[:1000] or "There is no text to summarize."
        if step.tool == "memory_search":
            return self._search_day9_memory(args["query"])
        if step.tool == "memory_save":
            fact = MemoryFact.model_validate(args)
            if re.search(r"(?i)\b(password|api[ _-]?key|secret|credential|token|private key)\b", fact.key + " " + fact.fact):
                raise ToolFailure("Sensitive information cannot be saved as memory.")
            try:
                with sqlite3.connect(self.memory_db, timeout=3) as connection:
                    connection.execute("INSERT INTO memories(key,fact) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET fact=excluded.fact", (fact.key.casefold(), fact.fact))
            except sqlite3.Error:
                raise ToolFailure("Approved memory could not be saved to the local database.") from None
            return f"Saved memory: {fact.key}: {fact.fact}"
        raise ToolFailure("Unknown tool requested.")
