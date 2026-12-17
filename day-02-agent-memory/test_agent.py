"""Quota-free tests for Gemini requests and memory integration."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import errors

from agent import MemoryAgent
from memory import MemoryManager


class FakeModels:
    """Capture requests and return prepared responses without network access."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate_content(self, **request):
        self.requests.append(request)
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def text_response(text):
    return SimpleNamespace(text=text)


@pytest.fixture
def disable_dotenv_loading(monkeypatch):
    """Keep tests from loading the real project-root .env file."""
    monkeypatch.setattr("agent.load_dotenv", lambda **_kwargs: None)


def test_gemini_roles_prompt_once_and_complete_turns_are_preserved(
    tmp_path, disable_dotenv_loading
):
    memory = MemoryManager(tmp_path / "history.json", window_size=3)
    memory.add_turn("Old question", "Old answer")
    memory.add_turn("Recent question", "Recent answer")
    client = FakeClient([text_response("New answer")])
    agent = MemoryAgent(memory_manager=memory, client=client)

    response = agent.run("Current prompt")

    sent = client.models.requests[0]["contents"]
    assert [(item.role, item.parts[0].text) for item in sent] == [
        ("user", "Recent question"),
        ("model", "Recent answer"),
        ("user", "Current prompt"),
    ]
    assert sum(
        item.parts[0].text == "Current prompt" for item in sent
    ) == 1
    assert response.success
    assert memory.get_messages()[-2:] == [
        {"role": "user", "content": "Current prompt"},
        {"role": "assistant", "content": "New answer"},
    ]


def test_api_failure_returns_valid_failure_and_does_not_save_turn(
    tmp_path, disable_dotenv_loading
):
    memory = MemoryManager(tmp_path / "history.json")
    client = FakeClient(
        [errors.APIError(code=503, response_json={"error": {"message": "offline"}})]
    )
    agent = MemoryAgent(memory_manager=memory, client=client)

    result = agent.run("Question")

    assert not result.success
    assert "HTTP 503" in result.error
    assert memory.get_messages() == []


@pytest.mark.parametrize("empty_text", [None, "", " \n"])
def test_empty_gemini_response_is_a_failure_and_is_not_saved(
    tmp_path, disable_dotenv_loading, empty_text
):
    memory = MemoryManager(tmp_path / "history.json")
    agent = MemoryAgent(
        memory_manager=memory,
        client=FakeClient([text_response(empty_text)]),
    )

    result = agent.run("Question")

    assert not result.success
    assert "did not contain answer text" in result.error
    assert memory.get_messages() == []


def test_missing_api_key_is_reported_without_constructing_a_gemini_client(
    tmp_path, monkeypatch, disable_dotenv_loading
):
    monkeypatch.setattr("agent.genai.Client", lambda **_kwargs: pytest.fail("client should not be created"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    memory = MemoryManager(tmp_path / "history.json")

    result = MemoryAgent(memory_manager=memory).run("Question")

    assert not result.success
    assert "GEMINI_API_KEY is missing" in result.error
    assert memory.get_messages() == []


def test_disk_failure_does_not_create_an_incomplete_turn(
    tmp_path, monkeypatch, disable_dotenv_loading
):
    memory = MemoryManager(tmp_path / "history.json")
    agent = MemoryAgent(
        memory_manager=memory,
        client=FakeClient([text_response("Answer")]),
    )
    monkeypatch.setattr(
        "memory.os.replace",
        lambda *_: (_ for _ in ()).throw(OSError("disk full")),
    )

    result = agent.run("Question")

    assert not result.success
    assert "could not save" in result.answer
    assert memory.get_messages() == []
