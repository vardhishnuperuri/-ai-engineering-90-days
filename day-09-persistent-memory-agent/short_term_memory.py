"""Recent conversation window backed by locally persisted message history."""

from __future__ import annotations

from typing import Any

from google.genai import types

from database import MemoryDatabase
from models import ConversationMessage


class ShortTermMemory:
    def __init__(self, database: MemoryDatabase, max_messages: int = 20):
        if type(max_messages) is not int or not 2 <= max_messages <= 100:
            raise ValueError("max_messages must be between 2 and 100.")
        self.database = database
        self.max_messages = max_messages
        self._messages = database.recent_messages(max_messages)

    @property
    def messages(self) -> list[ConversationMessage]:
        return list(self._messages)

    def context(self, pending_user: str) -> list[Any]:
        # Refresh from SQLite so another CLI/agent instance's saved turns are visible.
        self._messages = self.database.recent_messages(self.max_messages)
        contents = [
            types.Content(role=message.role, parts=[types.Part(text=message.content)])
            for message in self._messages[-self.max_messages:]
        ]
        contents.append(types.Content(role="user", parts=[types.Part(text=pending_user)]))
        return contents

    def add_turn(self, user: str, assistant: str) -> None:
        self.database.save_turn(user, assistant)
        # Reload from the authoritative store so sensitive text is redacted in RAM too.
        self._messages = self.database.recent_messages(self.max_messages)

    def clear(self) -> int:
        deleted = self.database.clear_history()
        self._messages.clear()
        return deleted
