"""Persistent, beginner-friendly conversation memory for the Day 2 agent.

Messages are saved as JSON in this folder. ``get_messages`` returns the full
conversation, while ``get_context`` returns only the most recent messages for
an LLM prompt.
"""

import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import List, Literal, Optional, TypedDict, Union

Role = Literal["user", "assistant"]
_VALID_ROLES = ("user", "assistant")
_DEFAULT_MEMORY_FILE = Path(__file__).resolve().parent / "memory.json"


class Message(TypedDict):
    """One conversation message, with its speaker and text."""

    role: Role
    content: str


class MemoryManager:
    """Keep the full conversation and provide a smaller context window.

    The default JSON file is ``memory.json`` beside this module. Messages are
    saved as they are added, and earlier messages are loaded when this class is
    created again.
    """

    def __init__(
        self,
        memory_file: Optional[Union[str, Path]] = None,
        window_size: int = 10,
    ) -> None:
        """Set the JSON file and context size, then load any saved messages."""
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise ValueError("window_size must be a positive whole number.")
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")

        self.memory_file = (
            Path(memory_file) if memory_file is not None else _DEFAULT_MEMORY_FILE
        )
        self.window_size = window_size
        self._messages: List[Message] = []
        self._history_corrupted = False
        self.load()

    def add_message(self, role: Role, content: str) -> None:
        """Add a user or assistant message and immediately save it to JSON."""
        message = self._make_message(role, content)
        candidate = self.get_messages() + [message]
        self._ensure_history_is_writable()
        self._write_messages_atomically(candidate)
        self._messages = candidate

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        """Validate and atomically add one complete user/assistant turn.

        Neither the in-memory history nor the existing JSON file is updated
        unless both messages have been validated and the replacement succeeds.
        """
        user = self._make_message("user", user_message)
        assistant = self._make_message("assistant", assistant_message)
        candidate = self.get_messages() + [user, assistant]

        self._ensure_history_is_writable()
        self._write_messages_atomically(candidate)
        self._messages = candidate

    def get_messages(self) -> List[Message]:
        """Return a copy of the complete conversation history."""
        return [message.copy() for message in self._messages]

    def get_context(self) -> List[Message]:
        """Return only the newest messages, without deleting older history.

        The window counts individual messages, not user/assistant pairs.
        """
        return [message.copy() for message in self._messages[-self.window_size :]]

    def save(self) -> None:
        """Write the complete message history to the configured JSON file."""
        self._ensure_history_is_writable()
        self._write_messages_atomically(self.get_messages())

    def load(self) -> None:
        """Load and validate saved messages, or start empty if the file is absent.

        A malformed JSON file is left untouched for recovery, and a warning is
        shown so that the problem is not hidden.
        """
        try:
            with self.memory_file.open("r", encoding="utf-8") as memory_file:
                stored_data = json.load(memory_file)
        except FileNotFoundError:
            self._messages = []
            self._history_corrupted = False
            return
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            self._handle_corrupt_file(error)
            return

        try:
            self._messages = self._validate_messages(stored_data)
            self._history_corrupted = False
        except ValueError as error:
            self._handle_corrupt_file(error)

    def clear(self) -> None:
        """Delete the saved conversation and clear it from memory."""
        try:
            self.memory_file.unlink()
        except FileNotFoundError:
            pass
        self._messages.clear()
        self._history_corrupted = False

    @staticmethod
    def _make_message(role: Role, content: str) -> Message:
        """Validate one message before it is added to a candidate history."""
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise ValueError("role must be either 'user' or 'assistant'.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content must be non-empty text.")
        return {"role": role, "content": content}

    def _ensure_history_is_writable(self) -> None:
        """Refuse to replace a file known to contain invalid conversation data."""
        if self._history_corrupted:
            raise RuntimeError(
                "Memory history is corrupted. Clear it explicitly before saving."
            )
        if not self.memory_file.exists():
            return

        try:
            with self.memory_file.open("r", encoding="utf-8") as memory_file:
                stored_data = json.load(memory_file)
            self._validate_messages(stored_data)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
            self._history_corrupted = True
            warnings.warn(
                "Memory at {0} is corrupted; it will not be overwritten. "
                "Clear it explicitly to start a new history ({1}).".format(
                    self.memory_file, error
                ),
                RuntimeWarning,
                stacklevel=2,
            )
            raise RuntimeError(
                "Memory history is corrupted. Clear it explicitly before saving."
            ) from error

    def _write_messages_atomically(self, messages: List[Message]) -> None:
        """Write messages beside the destination, then atomically replace it."""
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.memory_file.parent),
                prefix="memory-tmp-",
                suffix=".json",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(messages, temporary_file, ensure_ascii=False, indent=2)
                temporary_file.write("\n")
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, self.memory_file)
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass

    @staticmethod
    def _validate_messages(stored_data: object) -> List[Message]:
        """Check that JSON contains a list of supported user/assistant messages."""
        if not isinstance(stored_data, list):
            raise ValueError("the top-level JSON value must be a list")

        messages: List[Message] = []
        for index, item in enumerate(stored_data):
            if not isinstance(item, dict):
                raise ValueError("message {0} must be an object".format(index))
            if set(item) != {"role", "content"}:
                raise ValueError(
                    "message {0} must contain only role and content".format(index)
                )

            role = item.get("role")
            content = item.get("content")
            if not isinstance(role, str) or role not in _VALID_ROLES:
                raise ValueError("message {0} has an unsupported role".format(index))
            if not isinstance(content, str):
                raise ValueError("message {0} content must be text".format(index))
            messages.append({"role": role, "content": content})
        return messages

    def _handle_corrupt_file(self, error: Exception) -> None:
        """Start with empty memory and warn without overwriting damaged JSON."""
        self._messages = []
        self._history_corrupted = True
        warnings.warn(
            "Could not load memory from {0}; starting with an empty history. "
            "The file was left unchanged ({1}).".format(self.memory_file, error),
            RuntimeWarning,
            stacklevel=2,
        )
