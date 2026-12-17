"""Mocked smoke tests for the Day 2 interactive command-line interface."""

from unittest.mock import Mock

import pytest

import main
from schemas import AgentResponse


@pytest.fixture
def fake_cli(monkeypatch):
    messages = [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
    ]
    memory = Mock()
    memory.get_messages.side_effect = lambda: [message.copy() for message in messages]
    memory.get_context.side_effect = lambda: [messages[-1].copy()] if messages else []

    def clear():
        messages.clear()

    memory.clear.side_effect = clear
    agent = Mock()
    agent.run.return_value = AgentResponse(answer="Mock answer", success=True)
    monkeypatch.setattr(main, "MemoryManager", Mock(return_value=memory))
    monkeypatch.setattr(main, "MemoryAgent", Mock(return_value=agent))
    return memory, agent


def test_commands_clear_confirmation_and_prompt_routing(fake_cli, monkeypatch, capsys):
    memory, agent = fake_cli
    answers = iter(
        [
            "",
            "/help",
            "/history",
            "/context",
            "/clear",
            "no",
            "/clear",
            "yes",
            "A question",
            "/unknown",
            "/exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    assert main.main() == 0

    output = capsys.readouterr().out
    assert "Restored 2 message(s)" in output
    assert "Commands:" in output
    assert "Earlier question" in output
    assert "Active sliding-window context:" in output
    assert "Clear cancelled; saved history was kept." in output
    assert "Saved conversation history cleared." in output
    assert "Unknown command." in output
    assert "Assistant: Mock answer" in output
    memory.clear.assert_called_once_with()
    agent.run.assert_called_once_with("A question")


def test_agent_failure_is_displayed_without_starting_another_request(
    fake_cli, monkeypatch, capsys
):
    _, agent = fake_cli
    agent.run.return_value = AgentResponse(
        answer="Friendly failure",
        success=False,
        error="The request failed.",
    )
    answers = iter(["A question", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    assert main.main() == 0

    output = capsys.readouterr().out
    assert "couldn't complete that request: The request failed." in output


@pytest.mark.parametrize(
    ("input_error", "expected_text"),
    [
        (EOFError, "End of input. Goodbye!"),
        (KeyboardInterrupt, "Goodbye!"),
    ],
)
def test_application_exits_gracefully_on_eof_or_interrupt(
    fake_cli, monkeypatch, capsys, input_error, expected_text
):
    monkeypatch.setattr(
        "builtins.input",
        Mock(side_effect=input_error),
    )

    assert main.main() == 0

    output = capsys.readouterr().out
    assert expected_text in output
    fake_cli[1].run.assert_not_called()
