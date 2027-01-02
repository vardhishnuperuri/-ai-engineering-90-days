"""Offline tests for persistent memory, SQLite, and Gemini response flow."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import main
from agent import PersistentMemoryAgent
from database import DatabaseError, MemoryDatabase
from memory_manager import MemoryManager
from memory_retrieval import MemoryRetrieval
from short_term_memory import ShortTermMemory


class FakeClient:
    def __init__(self, text="Mocked Gemini response", failure=None):
        self.models = Mock()
        if failure is not None:
            self.models.generate_content.side_effect = failure
        else:
            self.models.generate_content.return_value = SimpleNamespace(text=text)


def make_agent(path, text="Mocked Gemini response", failure=None, max_messages=20):
    database = MemoryDatabase(path)
    client = FakeClient(text, failure)
    return PersistentMemoryAgent(client, "mock-model", database, max_messages), client, database


def test_sqlite_initialization_creates_both_tables(tmp_path):
    path = tmp_path / "nested" / "memory.sqlite3"
    database = MemoryDatabase(path)
    with sqlite3.connect(path) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"memories", "conversation_history"} <= names
    assert database.memories() == []


def test_memory_insertion_duplicate_prevention_and_update(tmp_path):
    database = MemoryDatabase(tmp_path / "agent.sqlite3")
    first_action, first = database.add_memory("Preferred Programming Language", "Python")
    same_action, same = database.add_memory("preferred programming language", "Python")
    update_action, updated = database.add_memory("preferred programming language", "Rust")
    assert first_action == "added"
    assert same_action == "unchanged"
    assert same.id == first.id == updated.id
    assert update_action == "updated"
    assert len(database.memories()) == 1
    assert updated.fact == "Rust"


def test_memory_retrieval_ranks_relevant_records(tmp_path):
    database = MemoryDatabase(tmp_path / "agent.sqlite3")
    database.add_memory("favorite programming language", "Python")
    database.add_memory("active project", "Garden assistant")
    retrieval = MemoryRetrieval(MemoryManager(database))
    matches = retrieval.retrieve("What is my favourite programming language?")
    assert [item.fact for item in matches] == ["Python"]


def test_memory_deletion_targets_one_record(tmp_path):
    database = MemoryDatabase(tmp_path / "agent.sqlite3")
    _, first = database.add_memory("favorite language", "Python")
    _, second = database.add_memory("active project", "Agent")
    assert database.delete_memory(first.id) is True
    assert database.delete_memory(first.id) is False
    assert [item.id for item in database.memories()] == [second.id]


def test_conversation_history_is_saved_and_loaded(tmp_path):
    path = tmp_path / "agent.sqlite3"
    first = MemoryDatabase(path)
    first.save_turn("Hello", "Hi there")
    restarted = MemoryDatabase(path)
    messages = restarted.recent_messages()
    assert [(item.role, item.content) for item in messages] == [("user", "Hello"), ("model", "Hi there")]


def test_short_term_memory_enforces_context_window(tmp_path):
    database = MemoryDatabase(tmp_path / "agent.sqlite3")
    for index in range(3):
        database.save_turn(f"Question {index}", f"Answer {index}")
    memory = ShortTermMemory(database, max_messages=4)
    assert [item.content for item in memory.messages] == ["Question 1", "Answer 1", "Question 2", "Answer 2"]
    assert len(memory.context("Next question")) == 5
    assert memory.context("Next question")[-1].parts[0].text == "Next question"


def test_context_includes_retrieved_memory_and_recent_conversation(tmp_path):
    agent, client, database = make_agent(tmp_path / "agent.sqlite3", "You prefer Python.")
    database.add_memory("preferred programming language", "Python")
    database.save_turn("I work on an agent", "That sounds useful.")
    result = agent.ask("Which programming language do I prefer?")
    request = client.models.generate_content.call_args.kwargs
    assert result.memories[0].fact == "Python"
    assert "preferred programming language: Python" in request["config"]["system_instruction"]
    assert request["contents"][0].parts[0].text == "I work on an agent"
    assert request["contents"][-1].parts[0].text == "Which programming language do I prefer?"


def test_agent_saves_user_fact_and_response_for_later_instance(tmp_path):
    path = tmp_path / "agent.sqlite3"
    first, first_client, _ = make_agent(path, "I will remember that your favourite programming language is Python.")
    first.ask("My favourite programming language is Python.")
    assert first_client.models.generate_content.call_count == 1

    second, second_client, _ = make_agent(path, "Your favourite programming language is Python.")
    result = second.ask("What is my favourite programming language?")
    assert [memory.fact for memory in result.memories] == ["Python"]
    request = second_client.models.generate_content.call_args.kwargs
    assert "favourite programming language: Python" in request["config"]["system_instruction"]
    assert request["contents"][0].parts[0].text == "My favourite programming language is Python."


def test_gemini_response_is_mocked_and_conversation_is_persisted(tmp_path):
    agent, client, database = make_agent(tmp_path / "agent.sqlite3", "Mocked answer")
    result = agent.ask("Hello")
    assert result.answer == "Mocked answer"
    client.models.generate_content.assert_called_once()
    assert [(item.role, item.content) for item in database.recent_messages()] == [
        ("user", "Hello"), ("model", "Mocked answer")
    ]


def test_clear_history_preserves_long_term_memory(tmp_path):
    database = MemoryDatabase(tmp_path / "agent.sqlite3")
    _, record = database.add_memory("preferred language", "Python")
    database.save_turn("Hello", "Hi")
    short_term = ShortTermMemory(database)
    assert short_term.clear() == 2
    assert short_term.messages == []
    assert database.memories()[0].id == record.id
    assert database.recent_messages() == []


def test_sensitive_messages_are_neither_sent_nor_saved(tmp_path):
    agent, client, database = make_agent(tmp_path / "agent.sqlite3")
    result = agent.ask("My API key is very-secret-value")
    assert result.error == "sensitive message blocked"
    client.models.generate_content.assert_not_called()
    assert database.recent_messages() == []
    assert database.memories() == []


def test_sensitive_assistant_output_is_redacted_from_history(tmp_path):
    agent, _, database = make_agent(tmp_path / "agent.sqlite3", "The password is private-value")
    agent.ask("Tell me a greeting")
    messages = database.recent_messages()
    assert messages[-1].content.startswith("[message omitted")
    assert "private-value" not in messages[-1].content


def test_sensitive_history_already_in_database_is_redacted_before_context(tmp_path):
    path = tmp_path / "agent.sqlite3"
    database = MemoryDatabase(path)
    database.save_turn("Hello", "Hi")
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE conversation_history SET content = ? WHERE role = 'model'", ("My API key is hidden-token",))
    agent, client, _ = make_agent(path, "Safe response")
    assert agent.ask("Continue our chat").answer == "Safe response"
    previous = client.models.generate_content.call_args.kwargs["contents"][1].parts[0].text
    assert previous.startswith("[message omitted")
    assert "hidden-token" not in previous


def test_gemini_failure_does_not_store_unanswered_turn(tmp_path):
    agent, client, database = make_agent(tmp_path / "agent.sqlite3", failure=RuntimeError("credential payload"))
    result = agent.ask("Hello")
    assert result.error == "Gemini request failed"
    assert "credential payload" not in result.answer
    assert database.recent_messages() == []
    client.models.generate_content.assert_called_once()


def test_database_errors_are_converted_to_safe_messages(tmp_path):
    path = tmp_path / "agent.sqlite3"
    database = MemoryDatabase(path)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE memories")
    with pytest.raises(DatabaseError, match="Could not read memories"):
        database.memories()


def test_database_initialization_failure_is_handled(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a directory", encoding="utf-8")
    with pytest.raises(DatabaseError, match="initialize"):
        MemoryDatabase(blocked / "agent.sqlite3")


def test_invalid_memory_data_is_not_displayed(tmp_path):
    path = tmp_path / "agent.sqlite3"
    database = MemoryDatabase(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO memories(key,fact,created_at,updated_at) VALUES(?,?,?,?)",
            ("Bad Key", "fact", datetime.now(timezone.utc).isoformat(), datetime.now(timezone.utc).isoformat()),
        )
    with pytest.raises(DatabaseError, match="invalid or sensitive"):
        database.memories()


def test_cli_can_list_delete_and_clear_history(tmp_path, monkeypatch, capsys):
    database = MemoryDatabase(tmp_path / "agent.sqlite3")
    _, record = database.add_memory("preferred language", "Python")
    database.save_turn("Hello", "Hi")
    monkeypatch.setattr(main, "DATABASE_PATH", database.path)
    monkeypatch.setattr(main, "load_dotenv", lambda *_args: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    inputs = iter(["/memories", f"/forget {record.id}", "/clear", "/exit"])
    monkeypatch.setattr("builtins.input", lambda *_args: next(inputs))
    assert main.main() == 0
    output = capsys.readouterr().out
    assert f"[{record.id}] preferred language: Python" in output
    assert "Memory deleted" in output
    assert "Long-term memories are kept" in output
    assert database.memories() == []
    assert database.recent_messages() == []


def test_missing_api_key_response_is_safe(tmp_path):
    database = MemoryDatabase(tmp_path / "agent.sqlite3")
    agent = PersistentMemoryAgent(None, "mock-model", database)
    result = agent.ask("Hello")
    assert result.error == "missing API key"
    assert "GEMINI_API_KEY" in result.answer
    assert database.recent_messages() == []

