"""Offline tests for arithmetic, dispatch, and Gemini conversation behavior."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent import CalculatorAgent
from calculator import calculate, dispatch_tool


@pytest.mark.parametrize(
    ("operation", "a", "b", "expected"),
    [("add", 5, 3, 8), ("subtract", 5, 3, 2), ("multiply", 5, 3, 15), ("divide", 6, 3, 2)],
)
def test_calculator_operations(operation, a, b, expected):
    assert calculate(operation, a, b) == expected


@pytest.mark.parametrize(
    "operation,a,b", [("power", 2, 3), ("divide", 1, 0), ("add", True, 3), ("add", float("inf"), 1)]
)
def test_invalid_calculator_inputs(operation, a, b):
    with pytest.raises(ValueError):
        calculate(operation, a, b)


def test_dispatch_validates_tool_name_and_exact_arguments():
    assert dispatch_tool("calculate", {"operation": "add", "a": 1, "b": 2}) == {"result": 3}
    with pytest.raises(ValueError):
        dispatch_tool("run_code", {})
    with pytest.raises(ValueError):
        dispatch_tool("calculate", {"operation": "add", "a": 1, "b": 2, "extra": "x"})


def response(text=None, calls=None, content=None):
    return SimpleNamespace(text=text, function_calls=calls or [], candidates=[SimpleNamespace(content=content)] if content else [])


def test_normal_text_does_not_call_tool():
    client = Mock()
    client.models.generate_content.return_value = response("Hello! How can I help?")
    result = CalculatorAgent(client).ask("Hello")
    assert result.answer == "Hello! How can I help?"
    assert client.models.generate_content.call_count == 1


def test_dispatches_call_and_returns_result_for_final_answer():
    model_content = SimpleNamespace(role="model", parts=[])
    client = Mock()
    client.models.generate_content.side_effect = [
        response(calls=[SimpleNamespace(name="calculate", args={"operation": "multiply", "a": 148, "b": 37})], content=model_content),
        response("148 times 37 is 5,476."),
    ]
    result = CalculatorAgent(client).ask("What is 148 times 37?")
    assert result.answer == "148 times 37 is 5,476."
    assert client.models.generate_content.call_count == 2
    sent = client.models.generate_content.call_args_list[1].kwargs["contents"]
    function_part = sent[-1].parts[0]
    assert function_part.function_response.response == {"result": 5476}


def test_invalid_tool_request_is_returned_as_safe_tool_error():
    client = Mock()
    client.models.generate_content.side_effect = [
        response(calls=[SimpleNamespace(name="unknown", args={})], content=SimpleNamespace(role="model", parts=[])),
        response("I could not run that tool."),
    ]
    assert CalculatorAgent(client).ask("Do a thing").answer == "I could not run that tool."


def test_api_failure_is_safe_and_does_not_echo_exception():
    client = Mock()
    client.models.generate_content.side_effect = RuntimeError("secret=do-not-print")
    result = CalculatorAgent(client).ask("Hello")
    assert result.error == "API failure"
    assert "do-not-print" not in result.answer


def test_malformed_response_is_handled():
    client = Mock()
    client.models.generate_content.return_value = response()
    result = CalculatorAgent(client).ask("Hello")
    assert result.error == "malformed response"


def test_turn_limit_is_enforced():
    client = Mock()
    client.models.generate_content.return_value = response(
        calls=[SimpleNamespace(name="calculate", args={"operation": "add", "a": 1, "b": 2})],
        content=SimpleNamespace(role="model", parts=[]),
    )
    result = CalculatorAgent(client, max_turns=1).ask("What is one plus two?")
    assert result.error == "turn limit"
    assert client.models.generate_content.call_count == 1


def test_missing_credentials_cli_message(monkeypatch, capsys):
    import main

    monkeypatch.setattr(main, "load_dotenv", lambda *_args: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["main.py", "--ask", "Hello"])
    assert main.main() == 1
    assert "GEMINI_API_KEY is missing" in capsys.readouterr().out
