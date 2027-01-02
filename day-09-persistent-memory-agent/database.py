"""Parameterized SQLite storage for long-term facts and conversation turns."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from models import ConversationMessage, MemoryRecord

MAX_MEMORIES = 300
MAX_TEXT = 6000
_KEY = re.compile(r"[^a-z0-9]+")
_SENSITIVE = re.compile(
    r"\b(password|passcode|api[ _-]?key|access[ _-]?token|secret|credential|"
    r"credit[ _-]?card|debit[ _-]?card|card[ _-]?number|cvv|pin|"
    r"bank[ _-]?(account|password|routing)|account[ _-]?number|routing[ _-]?number|"
    r"ssn|social[ _-]?security|passport|private[ _-]?key|recovery[ _-]?phrase)\b",
    re.IGNORECASE,
)


class DatabaseError(RuntimeError):
    """Safe message for local persistence errors."""


def normalize_key(key: str) -> str:
    if not isinstance(key, str):
        raise DatabaseError("Memory key must be text.")
    clean = _KEY.sub("_", key.casefold()).strip("_")
    if not clean or len(clean) > 80:
        raise DatabaseError("Memory key must contain 1 to 80 characters.")
    return clean


def is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(text))


def safe_local_text(text: str) -> str:
    """Replace complete credential-bearing messages before local persistence."""
    if is_sensitive(text):
        return "[message omitted from local history because it may contain sensitive information]"
    if not isinstance(text, str) or not text.strip():
        return "[empty message]"
    return " ".join(text.split())[:MAX_TEXT]


class MemoryDatabase:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS memories ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL UNIQUE, "
                    "fact TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS conversation_history ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL CHECK(role IN ('user','model')), "
                    "content TEXT NOT NULL, created_at TEXT NOT NULL)"
                )
        except (sqlite3.Error, OSError):
            raise DatabaseError("Could not initialize the local SQLite database.") from None

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _memory(row: tuple) -> MemoryRecord:
        try:
            record = MemoryRecord(id=row[0], key=row[1], fact=row[2], created_at=datetime.fromisoformat(row[3]), updated_at=datetime.fromisoformat(row[4]))
            if normalize_key(record.key) != record.key or is_sensitive(record.key + " " + record.fact):
                raise ValueError("unsafe memory")
            return record
        except (TypeError, ValueError, IndexError):
            raise DatabaseError("A stored memory record is invalid or sensitive; it was not displayed.") from None

    def add_memory(self, key: str, fact: str) -> tuple[str, MemoryRecord]:
        normalized = normalize_key(key)
        if not isinstance(fact, str) or not fact.strip() or len(fact.strip()) > 600:
            raise DatabaseError("Memory fact must contain 1 to 600 characters.")
        clean_fact = " ".join(fact.split())
        if is_sensitive(normalized + " " + clean_fact):
            raise DatabaseError("Sensitive information is not saved as memory.")
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT id, key, fact, created_at, updated_at FROM memories WHERE key = ?", (normalized,)
                ).fetchone()
                now = self._now()
                if row and row[2] == clean_fact:
                    return "unchanged", self._memory(row)
                if not row:
                    count = connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                    if count >= MAX_MEMORIES:
                        raise DatabaseError(f"Memory limit reached ({MAX_MEMORIES}).")
                    connection.execute(
                        "INSERT INTO memories(key, fact, created_at, updated_at) VALUES(?, ?, ?, ?)",
                        (normalized, clean_fact, now, now),
                    )
                    action = "added"
                else:
                    connection.execute("UPDATE memories SET fact = ?, updated_at = ? WHERE id = ?", (clean_fact, now, row[0]))
                    action = "updated"
                saved = connection.execute(
                    "SELECT id, key, fact, created_at, updated_at FROM memories WHERE key = ?", (normalized,)
                ).fetchone()
                return action, self._memory(saved)
        except DatabaseError:
            raise
        except sqlite3.Error:
            raise DatabaseError("Could not save the memory to SQLite.") from None

    def memories(self) -> list[MemoryRecord]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT id, key, fact, created_at, updated_at FROM memories ORDER BY id"
                ).fetchall()
            return [self._memory(row) for row in rows]
        except DatabaseError:
            raise
        except sqlite3.Error:
            raise DatabaseError("Could not read memories from SQLite.") from None

    def delete_memory(self, memory_id: int) -> bool:
        if type(memory_id) is not int or memory_id < 1:
            raise DatabaseError("Memory ID must be a positive integer.")
        try:
            with self._connect() as connection:
                cursor = connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                return cursor.rowcount == 1
        except sqlite3.Error:
            raise DatabaseError("Could not delete the memory from SQLite.") from None

    def save_turn(self, user: str, assistant: str) -> None:
        user_text, assistant_text = safe_local_text(user), safe_local_text(assistant)
        now = self._now()
        try:
            with self._connect() as connection:
                connection.executemany(
                    "INSERT INTO conversation_history(role, content, created_at) VALUES(?, ?, ?)",
                    (("user", user_text, now), ("model", assistant_text, now)),
                )
        except sqlite3.Error:
            raise DatabaseError("Could not save conversation history to SQLite.") from None

    def recent_messages(self, limit: int = 20) -> list[ConversationMessage]:
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("Message limit must be between 1 and 200.")
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT role, content, created_at FROM conversation_history ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            rows.reverse()
            messages = []
            for row in rows:
                if not isinstance(row[1], str) or not isinstance(row[2], str):
                    raise ValueError("invalid stored message")
                messages.append(
                    ConversationMessage(
                        role=row[0],
                        content=safe_local_text(row[1]),
                        created_at=datetime.fromisoformat(row[2]),
                    )
                )
            return messages
        except sqlite3.Error:
            raise DatabaseError("Could not read conversation history from SQLite.") from None
        except ValueError:
            raise DatabaseError("Stored conversation history contains an invalid record.") from None

    def clear_history(self) -> int:
        try:
            with self._connect() as connection:
                cursor = connection.execute("DELETE FROM conversation_history")
                return cursor.rowcount
        except sqlite3.Error:
            raise DatabaseError("Could not clear conversation history from SQLite.") from None
