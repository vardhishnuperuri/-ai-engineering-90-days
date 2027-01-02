"""Validated fact extraction and persistent long-term memory operations."""

from __future__ import annotations

import re

from database import DatabaseError, MemoryDatabase, is_sensitive
from models import MemoryRecord

_FACT_PATTERNS = (
    re.compile(r"^\s*(?:please\s+)?remember that my (?P<key>[a-z][a-z ]{1,55}?) is (?P<fact>.+?)\s*[.!]?\s*$", re.I),
    re.compile(r"^\s*my (?P<key>[a-z][a-z ]{1,55}?) is (?P<fact>.+?)\s*[.!]?\s*$", re.I),
    re.compile(r"^\s*i am learning (?P<fact>.+?)\s*[.!]?\s*$", re.I),
    re.compile(r"^\s*i prefer (?P<fact>.+?)\s*[.!]?\s*$", re.I),
)


class LongTermMemory:
    def __init__(self, database: MemoryDatabase):
        self.database = database

    def extract_and_save(self, user_text: str) -> str | None:
        if not isinstance(user_text, str) or is_sensitive(user_text):
            return None
        for index, pattern in enumerate(_FACT_PATTERNS):
            match = pattern.match(user_text)
            if not match:
                continue
            key = match.groupdict().get("key")
            fact = match.group("fact").strip()
            if key is None:
                key = "current_learning_goal" if index == 2 else "response_preference"
            self.database.add_memory(key, fact)
            return key
        return None

    def all(self) -> list[MemoryRecord]:
        return self.database.memories()

    def delete(self, memory_id: int) -> bool:
        return self.database.delete_memory(memory_id)
