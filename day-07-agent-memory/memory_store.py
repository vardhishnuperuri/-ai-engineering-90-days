"""Validated persistent user facts stored in a small local SQLite database."""

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MAX_MEMORIES = 200
MAX_KEY_LENGTH = 80
MAX_FACT_LENGTH = 600
_SENSITIVE = re.compile(
    r"\b(password|passcode|api[ _-]?key|access[ _-]?token|secret|credential|"
    r"credit[ _-]?card|debit[ _-]?card|card[ _-]?number|cvv|pin|"
    r"bank[ _-]?(account|password|routing)|account[ _-]?number|routing[ _-]?number|"
    r"ssn|social[ _-]?security|passport|private[ _-]?key|recovery[ _-]?phrase|"
    r"salary|income|medical[ _-]?record|address|email|phone|date[ _-]?of[ _-]?birth)\b",
    re.IGNORECASE,
)


class MemoryStoreError(RuntimeError):
    """Safe error for invalid or unavailable persistent memory data."""


@dataclass(frozen=True)
class Memory:
    key: str
    fact: str
    updated_at: str


def normalize_key(key: str) -> str:
    if not isinstance(key, str):
        raise MemoryStoreError("Memory key must be text.")
    normalized = re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")
    if not normalized or len(normalized) > MAX_KEY_LENGTH:
        raise MemoryStoreError("Memory key must contain 1 to 80 simple characters.")
    return normalized


class MemoryStore:
    def __init__(self, database: Path, max_memories: int = MAX_MEMORIES):
        if type(max_memories) is not int or not 1 <= max_memories <= MAX_MEMORIES:
            raise ValueError(f"max_memories must be between 1 and {MAX_MEMORIES}.")
        self.database = Path(database)
        self.max_memories = max_memories
        try:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS memories ("
                    "key TEXT PRIMARY KEY, fact TEXT NOT NULL, updated_at TEXT NOT NULL)"
                )
        except sqlite3.Error:
            raise MemoryStoreError("Could not initialize the local memory database.") from None
        except OSError:
            raise MemoryStoreError("Could not access the local memory database folder.") from None

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=5)

    @staticmethod
    def _validate_fact(key: str, fact: str) -> tuple[str, str]:
        normalized = normalize_key(key)
        if not isinstance(fact, str) or not fact.strip() or len(fact.strip()) > MAX_FACT_LENGTH:
            raise MemoryStoreError("Memory fact must contain 1 to 600 characters.")
        clean_fact = " ".join(fact.split())
        if _SENSITIVE.search(normalized.replace("_", " ")) or _SENSITIVE.search(clean_fact):
            raise MemoryStoreError("Sensitive credentials or private details are not saved.")
        return normalized, clean_fact

    @staticmethod
    def _record(row: tuple[object, object, object]) -> Memory:
        key, fact, updated_at = row
        if (
            not isinstance(key, str)
            or len(key) > MAX_KEY_LENGTH
            or not isinstance(fact, str)
            or not fact.strip()
            or len(fact) > MAX_FACT_LENGTH
            or not isinstance(updated_at, str)
            or not updated_at
        ):
            raise MemoryStoreError("A stored memory record is invalid; it was not displayed.")
        try:
            if normalize_key(key) != key:
                raise MemoryStoreError("invalid key")
        except MemoryStoreError:
            raise MemoryStoreError("A stored memory record is invalid; it was not displayed.") from None
        if _SENSITIVE.search(key.replace("_", " ")) or _SENSITIVE.search(fact):
            raise MemoryStoreError("A sensitive or invalid memory record was found; it was not displayed.")
        return Memory(key, fact, updated_at)

    def remember(self, key: str, fact: str) -> str:
        """Add or update one fact; return added, updated, or unchanged."""
        normalized, clean_fact = self._validate_fact(key, fact)
        try:
            with self._connect() as connection:
                row = connection.execute("SELECT fact FROM memories WHERE key = ?", (normalized,)).fetchone()
                if row and row[0] == clean_fact:
                    return "unchanged"
                if row:
                    action = "updated"
                else:
                    count = connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                    if count >= self.max_memories:
                        raise MemoryStoreError(f"Memory limit reached ({self.max_memories}). Forget a memory first.")
                    action = "added"
                now = datetime.now(timezone.utc).isoformat(timespec="seconds")
                connection.execute(
                    "INSERT INTO memories(key, fact, updated_at) VALUES(?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET fact=excluded.fact, updated_at=excluded.updated_at",
                    (normalized, clean_fact, now),
                )
                return action
        except MemoryStoreError:
            raise
        except sqlite3.Error:
            raise MemoryStoreError("Could not save the memory to SQLite.") from None

    def all(self) -> list[Memory]:
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT key, fact, updated_at FROM memories ORDER BY key").fetchall()
            return [self._record(row) for row in rows]
        except MemoryStoreError:
            raise
        except sqlite3.Error:
            raise MemoryStoreError("Could not read memories from SQLite.") from None

    def forget(self, keyword: str) -> int:
        if not isinstance(keyword, str) or not keyword.strip():
            raise MemoryStoreError("Enter a keyword to forget.")
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "DELETE FROM memories WHERE instr(lower(key), lower(?)) > 0 "
                    "OR instr(lower(fact), lower(?)) > 0",
                    (keyword.strip(), keyword.strip()),
                )
                return cursor.rowcount
        except sqlite3.Error:
            raise MemoryStoreError("Could not delete matching memories from SQLite.") from None
