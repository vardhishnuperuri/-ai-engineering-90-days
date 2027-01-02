"""Small local SQLite memory store and explainable keyword retrieval."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

_SENSITIVE = re.compile(r"\b(password|passcode|api[ _-]?key|access[ _-]?token|secret|credential|credit[ _-]?card|cvv|private[ _-]?key)\b", re.I)
_TOKEN = re.compile(r"[^a-z0-9]+")
_STOP = {"a", "an", "and", "are", "do", "does", "for", "how", "i", "is", "it", "me", "my", "of", "the", "to", "what", "when", "where", "which", "who", "why", "you"}
_ALIAS = {"favourite": "favorite", "preferred": "favorite", "prefer": "favorite", "languages": "language", "projects": "project"}


class MemoryError(RuntimeError):
    """Credential-safe local memory error."""


class MemoryFact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: int
    key: str = Field(min_length=1, max_length=80)
    fact: str = Field(min_length=1, max_length=600)
    updated_at: str


def _terms(text: str) -> set[str]:
    return {_ALIAS.get(word, word) for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) > 1 and word not in _STOP}


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "key TEXT NOT NULL UNIQUE, fact TEXT NOT NULL, updated_at TEXT NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS run_history (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "objective TEXT NOT NULL, state_json TEXT NOT NULL, answer TEXT NOT NULL, created_at TEXT NOT NULL)"
                )
        except (sqlite3.Error, OSError):
            raise MemoryError("Could not initialize the Day 10 SQLite database.") from None

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def search(self, query: str, limit: int = 5) -> list[MemoryFact]:
        query_terms = _terms(query)
        if not query_terms:
            return []
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT id, key, fact, updated_at FROM memories").fetchall()
            ranked = []
            for row in rows:
                fact = MemoryFact(id=row[0], key=row[1], fact=row[2], updated_at=row[3])
                if _SENSITIVE.search(fact.key + " " + fact.fact):
                    continue
                overlap = query_terms & _terms(fact.key.replace("_", " ") + " " + fact.fact)
                if overlap:
                    ranked.append((len(overlap) / len(query_terms), len(overlap), fact.updated_at, fact))
            ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            return [item[3] for item in ranked[:limit]]
        except (sqlite3.Error, ValidationError):
            raise MemoryError("Could not retrieve valid memories from SQLite.") from None

    def save(self, key: str, fact: str) -> MemoryFact:
        if not isinstance(key, str) or not isinstance(fact, str):
            raise MemoryError("Memory key and fact must be text.")
        normalized = _TOKEN.sub("_", key.casefold()).strip("_")
        clean_fact = " ".join(fact.split())
        if not normalized or len(normalized) > 80 or not clean_fact or len(clean_fact) > 600:
            raise MemoryError("Memory key or fact is outside the allowed length.")
        if _SENSITIVE.search(normalized + " " + clean_fact):
            raise MemoryError("Sensitive information cannot be stored as memory.")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO memories(key, fact, updated_at) VALUES(?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET fact = excluded.fact, updated_at = excluded.updated_at",
                    (normalized, clean_fact, now),
                )
                row = connection.execute("SELECT id, key, fact, updated_at FROM memories WHERE key = ?", (normalized,)).fetchone()
            return MemoryFact(id=row[0], key=row[1], fact=row[2], updated_at=row[3])
        except (sqlite3.Error, ValidationError):
            raise MemoryError("Could not save the approved memory to SQLite.") from None

    def save_run(self, objective: str, state_json: str, answer: str) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        sensitive = _SENSITIVE.search(objective + " " + state_json + " " + answer)
        if sensitive:
            objective = "[objective omitted because it may contain sensitive information]"
            state_json = "[execution details omitted because they may contain sensitive information]"
            answer = "[answer omitted because it may contain sensitive information]"
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO run_history(objective, state_json, answer, created_at) VALUES(?, ?, ?, ?)",
                    (objective[:2000], state_json, answer[:6000], now),
                )
        except sqlite3.Error:
            raise MemoryError("Could not save execution history to SQLite.") from None
