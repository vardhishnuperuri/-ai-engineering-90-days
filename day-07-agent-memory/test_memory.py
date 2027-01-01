"""Offline tests for conversation and SQLite long-term memory behavior."""

import sqlite3
import types
from unittest.mock import Mock

import pytest
from google.genai import errors

import main
from agent import MemoryAgent
from conversation import Conversation
from memory_retrieval import MemoryRetrieval
from memory_store import MemoryStore, MemoryStoreError


def test_saves_retrieves_updates_and_deduplicates(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    assert store.remember("Preferred Programming Language", "Python") == "added"
    assert store.remember("preferred programming language", "Python") == "unchanged"
    assert store.remember("preferred programming language", "Rust") == "updated"
    found = MemoryRetrieval(store).retrieve("Which programming language do I prefer?")
    assert len(found) == 1
    assert found[0].key == "preferred_programming_language"
    assert found[0].fact == "Rust"
    assert len(store.all()) == 1


def test_explicit_delete_is_keyword_scoped(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    store.remember("preferred_language", "Python")
    store.remember("active_project", "Gemini memory agent")
    assert store.forget("language") == 1
    assert [memory.key for memory in store.all()] == ["active_project"]
    assert store.forget("%") == 0


def test_persistent_memories_survive_store_restart(tmp_path):
    database = tmp_path / "memories.sqlite3"
    first = MemoryStore(database)
    first.remember("current_learning_goal", "Build reliable AI agents")
    restarted = MemoryStore(database)
    assert restarted.all()[0].fact == "Build reliable AI agents"


def test_favourite_language_memory_retrieves_across_wording(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    store.remember("favourite programming language", "Python")
    restarted_store = MemoryStore(tmp_path / "memories.sqlite3")
    found = MemoryRetrieval(restarted_store).retrieve("What is my favourite programming language?")
    assert len(found) == 1
    assert found[0].fact == "Python"


def test_sensitive_information_is_excluded(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    for key, fact in [
        ("password", "not-for-storage"),
        ("api key", "hidden-value"),
        ("preferred style", "my credit card number is 4111"),
        ("email", "private@example.test"),
    ]:
        with pytest.raises(MemoryStoreError, match="Sensitive"):
            store.remember(key, fact)
    assert store.all() == []


def test_invalid_memory_record_is_handled(tmp_path):
    database = tmp_path / "memories.sqlite3"
    store = MemoryStore(database)
    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO memories VALUES(?, ?, ?)", ("Invalid Key", "fact", "now"))
    with pytest.raises(MemoryStoreError, match="invalid"):
        store.all()


def test_memory_limit_is_enforced(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3", max_memories=1)
    store.remember("first", "One")
    with pytest.raises(MemoryStoreError, match="limit reached"):
        store.remember("second", "Two")


def test_sqlite_initialization_failure_is_safe(tmp_path):
    blocked = tmp_path / "not-a-folder"
    blocked.write_text("occupied", encoding="utf-8")
    with pytest.raises(MemoryStoreError, match="database folder"):
        MemoryStore(blocked / "memories.sqlite3")


def test_conversation_context_is_bounded_and_clear_is_session_only(tmp_path):
    conversation = Conversation(max_messages=4)
    store = MemoryStore(tmp_path / "memories.sqlite3")
    store.remember("preferred_language", "Python")
    conversation.add_turn("old question", "old answer")
    conversation.add_turn("second question", "second answer")
    conversation.add_turn("latest question", "latest answer")
    assert len(conversation.messages) == 4
    assert conversation.messages[0].content == "second question"
    conversation.clear()
    assert conversation.messages == []
    assert store.all()[0].fact == "Python"


def test_conversation_rejects_empty_and_excessively_long_messages():
    conversation = Conversation(max_chars=10)
    with pytest.raises(ValueError, match="non-empty"):
        conversation.add_turn(" ", "answer")
    with pytest.raises(ValueError, match="too long"):
        conversation.add_turn("this message is too long", "answer")


class FakeClient:
    def __init__(self, response="Hello from Gemini!", failure=None):
        self.models = Mock()
        if failure is not None:
            self.models.generate_content.side_effect = failure
        else:
            self.models.generate_content.return_value = types.SimpleNamespace(text=response)


def make_agent(tmp_path, client):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    return MemoryAgent(client, "gemini-test", Conversation(), store), store


def test_agent_auto_saves_useful_fact_and_displays_retrieved_memory(tmp_path):
    client = FakeClient("Python is your preferred programming language.")
    agent, store = make_agent(tmp_path, client)
    first = agent.ask("My preferred programming language is Python.")
    assert first.answer == "Python is your preferred programming language."
    assert store.all()[0].fact == "Python"
    result = agent.ask("Which programming language do I prefer?")
    assert result.memories[0].key == "preferred_programming_language"
    request = client.models.generate_content.call_args.kwargs
    assert "Python" in request["config"]["system_instruction"]
    assert len(agent.conversation.messages) == 4


def test_favourite_language_is_saved_then_retrieved_by_fresh_agent(tmp_path):
    database = tmp_path / "memories.sqlite3"
    first_client = FakeClient("I will remember that.")
    first_agent = MemoryAgent(first_client, "gemini-test", Conversation(), MemoryStore(database))
    first_agent.ask("My favourite programming language is Python.")

    second_client = FakeClient("Your favourite programming language is Python.")
    second_agent = MemoryAgent(second_client, "gemini-test", Conversation(), MemoryStore(database))
    result = second_agent.ask("What is my favourite programming language?")

    assert [memory.fact for memory in result.memories] == ["Python"]
    config = second_client.models.generate_content.call_args.kwargs["config"]
    assert "favourite programming language: Python" in config["system_instruction"]


def test_cli_displays_memory_after_a_fresh_application_restart(tmp_path, monkeypatch, capsys):
    database = tmp_path / "memories.sqlite3"
    monkeypatch.setattr(main, "DATABASE", database)
    monkeypatch.setattr(main, "load_dotenv", lambda *_args: None)
    monkeypatch.setenv("GEMINI_API_KEY", "mock-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    calls = []

    class CliClient(FakeClient):
        def __init__(self):
            super().__init__("Python is your favourite programming language.")
            calls.append(self)

        def close(self):
            pass

    monkeypatch.setattr(main.genai, "Client", lambda **_kwargs: CliClient())
    inputs = iter(["My favourite programming language is Python.", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert main.main() == 0

    inputs = iter(["What is my favourite programming language?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert main.main() == 0

    output = capsys.readouterr().out
    assert "Memories used:" in output
    assert "favourite programming language: Python" in output
    second_config = calls[1].models.generate_content.call_args.kwargs["config"]
    assert "Python" in second_config["system_instruction"]


def test_agent_does_not_save_sensitive_natural_language_fact(tmp_path):
    agent, store = make_agent(tmp_path, FakeClient("I cannot store that private detail."))
    result = agent.ask("Remember that my password is never-store-this")
    assert result.error == ""
    assert store.all() == []


def test_empty_retrieval_and_unknown_personal_fact_are_explicit(tmp_path):
    client = FakeClient("You have not told me that yet.")
    agent, _ = make_agent(tmp_path, client)
    result = agent.ask("What is my favorite color?")
    assert result.memories == ()
    assert result.answer == "You have not told me that yet."
    assert client.models.generate_content.call_count == 1


@pytest.mark.parametrize(
    ("code", "status", "expected"),
    [(400, "INVALID_ARGUMENT", "HTTP 400"), (403, "PERMISSION_DENIED", "HTTP 403"), (404, "NOT_FOUND", "HTTP 404"), (429, "RESOURCE_EXHAUSTED", "HTTP 429"), (500, "INTERNAL", "HTTP 500")],
)
def test_agent_reports_api_failure_without_provider_payload(tmp_path, code, status, expected):
    failure = errors.APIError(code, {"error": {"status": status, "message": "hidden credential value"}})
    agent, _ = make_agent(tmp_path, FakeClient(failure=failure))
    result = agent.ask("Hello")
    assert expected in result.answer
    assert "hidden credential" not in result.answer


def test_agent_reports_missing_key_without_request_or_saving_history(tmp_path):
    client = FakeClient("unused")
    agent, _ = make_agent(tmp_path, None)
    result = agent.ask("Hello")
    assert result.error == "missing API key"
    assert "GEMINI_API_KEY is missing" in result.answer
    assert agent.conversation.messages == []
    client.models.generate_content.assert_not_called()


def test_cli_clear_does_not_delete_sqlite_memories(tmp_path, monkeypatch, capsys):
    database = tmp_path / "memories.sqlite3"
    store = MemoryStore(database)
    store.remember("preferred_language", "Python")
    monkeypatch.setattr(main, "DATABASE", database)
    monkeypatch.setattr(main, "load_dotenv", lambda *_args: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    inputs = iter(["/clear", "/memories", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert main.main() == 0
    output = capsys.readouterr().out
    assert "Current conversation cleared" in output
    assert "preferred language: Python" in output


def test_forget_requires_keyword(tmp_path):
    store = MemoryStore(tmp_path / "memories.sqlite3")
    with pytest.raises(MemoryStoreError, match="keyword"):
        store.forget(" ")
