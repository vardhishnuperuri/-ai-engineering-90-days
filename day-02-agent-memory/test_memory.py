"""Tests for persistent conversation storage and context windows."""

import json
import os
import warnings

import pytest

from memory import MemoryManager


def test_messages_are_stored_and_returned_without_exposing_internal_state(tmp_path):
    manager = MemoryManager(tmp_path / "history.json")

    manager.add_message("user", "Hello")
    messages = manager.get_messages()
    messages[0]["content"] = "Changed copy"

    assert manager.get_messages() == [{"role": "user", "content": "Hello"}]
    assert json.loads((tmp_path / "history.json").read_text(encoding="utf-8")) == [
        {"role": "user", "content": "Hello"}
    ]


def test_persistence_is_restored_after_constructing_a_new_manager(tmp_path):
    memory_file = tmp_path / "history.json"
    first = MemoryManager(memory_file)
    first.add_turn("Question", "Answer")

    restarted = MemoryManager(memory_file)

    assert restarted.get_messages() == [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ]


def test_context_is_limited_without_deleting_full_history(tmp_path):
    manager = MemoryManager(tmp_path / "history.json", window_size=3)
    manager.add_turn("Question 1", "Answer 1")
    manager.add_turn("Question 2", "Answer 2")

    assert [message["content"] for message in manager.get_context()] == [
        "Answer 1",
        "Question 2",
        "Answer 2",
    ]
    assert len(manager.get_messages()) == 4


def test_add_turn_replaces_file_atomically(tmp_path, monkeypatch):
    memory_file = tmp_path / "history.json"
    manager = MemoryManager(memory_file)
    replace = os.replace
    replacements = []

    def checked_replace(source, destination):
        replacements.append((source, destination))
        assert os.path.dirname(source) == os.path.dirname(destination)
        replace(source, destination)

    monkeypatch.setattr("memory.os.replace", checked_replace)
    manager.add_turn("Question", "Answer")

    assert len(replacements) == 1
    assert replacements[0][1] == memory_file
    assert json.loads(memory_file.read_text(encoding="utf-8")) == manager.get_messages()
    assert list(tmp_path.glob("memory-tmp-*.json")) == []


def test_failed_disk_replace_keeps_memory_and_saved_file_unchanged(
    tmp_path, monkeypatch
):
    memory_file = tmp_path / "history.json"
    manager = MemoryManager(memory_file)
    manager.add_turn("Existing question", "Existing answer")
    previous_history = manager.get_messages()
    previous_file = memory_file.read_bytes()
    monkeypatch.setattr("memory.os.replace", lambda *_: (_ for _ in ()).throw(OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        manager.add_turn("New question", "New answer")

    assert manager.get_messages() == previous_history
    assert memory_file.read_bytes() == previous_file
    assert list(tmp_path.glob("memory-tmp-*.json")) == []


def test_corrupt_json_is_not_overwritten_implicitly(tmp_path):
    memory_file = tmp_path / "history.json"
    corrupt_contents = "{not valid json"
    memory_file.write_text(corrupt_contents, encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        manager = MemoryManager(memory_file)

    with pytest.raises(RuntimeError, match="corrupted"):
        manager.add_turn("Question", "Answer")

    assert manager.get_messages() == []
    assert memory_file.read_text(encoding="utf-8") == corrupt_contents


def test_clear_removes_persisted_and_in_memory_history(tmp_path):
    memory_file = tmp_path / "history.json"
    manager = MemoryManager(memory_file)
    manager.add_turn("Question", "Answer")

    manager.clear()

    assert manager.get_messages() == []
    assert manager.get_context() == []
    assert not memory_file.exists()
