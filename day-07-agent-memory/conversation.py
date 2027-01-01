"""Bounded in-memory short-term conversation history."""

from dataclasses import dataclass
from typing import Any

from google.genai import types


@dataclass(frozen=True)
class Message:
    role: str
    content: str


class Conversation:
    """Keep a recent window in RAM; clearing it never touches long-term memory."""

    def __init__(self, max_messages: int = 20, max_chars: int = 6000):
        if type(max_messages) is not int or not 2 <= max_messages <= 100:
            raise ValueError("max_messages must be between 2 and 100.")
        if type(max_chars) is not int or not 1 <= max_chars <= 20000:
            raise ValueError("max_chars must be between 1 and 20000.")
        self.max_messages = max_messages
        self.max_chars = max_chars
        self._messages: list[Message] = []

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    def add_turn(self, user: str, assistant: str) -> None:
        if not isinstance(user, str) or not user.strip() or not isinstance(assistant, str) or not assistant.strip():
            raise ValueError("A conversation turn needs non-empty user and assistant text.")
        if len(user) > self.max_chars or len(assistant) > self.max_chars:
            raise ValueError("A conversation message is too long.")
        self._messages.extend((Message("user", user.strip()), Message("assistant", assistant.strip())))
        self._messages = self._messages[-self.max_messages:]

    def clear(self) -> None:
        self._messages.clear()

    def to_contents(self, pending_user: str | None = None) -> list[Any]:
        contents = [
            types.Content(role="user" if message.role == "user" else "model", parts=[types.Part(text=message.content)])
            for message in self._messages
        ]
        if pending_user is not None:
            contents.append(types.Content(role="user", parts=[types.Part(text=pending_user)]))
        return contents
