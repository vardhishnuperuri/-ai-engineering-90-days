from __future__ import annotations

import pytest

from state import PlanStep, WorkflowState
from tools import LocalTools, ToolArgumentError


VALID_ARGUMENTS = {
    "calculator": {"operation": "add", "a": 2, "b": 3},
    # filename is intentionally optional and defaults to searching local .txt files.
    "document_search": {"query": "Lantern"},
    "summarize": {"text": "First sentence. Second sentence."},
    "memory_search": {"query": "active project"},
    "memory_save": {"key": "active_project", "fact": "Cedar Workshop"},
}


def _execute(tmp_path, tool_name, arguments):
    tools = LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3")
    state = WorkflowState(workflow_id="tool-test", objective="Validate a tool call")
    step = PlanStep(step_id="step", description="Test", tool=tool_name, arguments=arguments)
    return tools.execute(step, state)


@pytest.mark.parametrize("tool_name", list(VALID_ARGUMENTS))
def test_each_tool_accepts_its_valid_argument_schema(tmp_path, tool_name):
    result = _execute(tmp_path, tool_name, VALID_ARGUMENTS[tool_name])
    assert isinstance(result, str)


@pytest.mark.parametrize(("tool_name", "arguments", "diagnostic"), [
    ("calculator", {"operation": "add", "a": 2}, "missing required field(s): b"),
    ("calculator", {"operation": "add", "a": 2, "b": 3, "extra": 4}, "unexpected field(s): extra"),
    ("calculator", {"operation": "add", "a": "2", "b": 3}, "invalid value/type for field(s): a"),
    ("document_search", {}, "missing required field(s): query"),
    ("document_search", {"query": "Lantern", "extra": "x"}, "unexpected field(s): extra"),
    ("document_search", {"query": 42}, "invalid value/type for field(s): query"),
    ("summarize", {}, "missing required field(s): text"),
    ("summarize", {"text": "text", "extra": "x"}, "unexpected field(s): extra"),
    ("summarize", {"text": 42}, "invalid value/type for field(s): text"),
    ("memory_search", {}, "missing required field(s): query"),
    ("memory_search", {"query": "project", "extra": "x"}, "unexpected field(s): extra"),
    ("memory_search", {"query": 42}, "invalid value/type for field(s): query"),
    ("memory_save", {"key": "project"}, "missing required field(s): fact"),
    ("memory_save", {"key": "project", "fact": "Cedar", "extra": "x"}, "unexpected field(s): extra"),
    ("memory_save", {"key": "project", "fact": 42}, "invalid value/type for field(s): fact"),
])
def test_each_tool_rejects_missing_extra_and_wrong_type_arguments(tmp_path, tool_name, arguments, diagnostic):
    with pytest.raises(ToolArgumentError, match=diagnostic.replace("(", r"\(").replace(")", r"\)")):
        _execute(tmp_path, tool_name, arguments)


def test_planning_contracts_are_derived_from_dispatch_models(tmp_path):
    tools = LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3")
    contracts = {contract["name"]: contract for contract in tools.planning_contracts()}
    assert set(contracts) == set(VALID_ARGUMENTS)
    doc_schema = contracts["document_search"]["arguments_schema"]
    assert "filename" in doc_schema["properties"]
    assert "filename" not in doc_schema.get("required", [])
    assert contracts["document_search"]["example"] == {
        "query": "Lantern Festival", "filename": "sample_guide.txt"
    }


def test_summarize_reference_receives_previous_tool_output(tmp_path):
    tools = LocalTools(tmp_path / "docs", tmp_path / "memory.sqlite3")
    state = WorkflowState(workflow_id="refs", objective="Find and summarize", execution_history=[{
        "step_id": "find_guide", "status": "completed", "detail": "sample_knowledge.txt:1: Lantern Day is held each October."
    }])
    step = PlanStep(step_id="summary", description="Summarize search", tool="summarize",
                    arguments={"text": "${find_guide}"})
    assert "Lantern Day" in tools.execute(step, state)
