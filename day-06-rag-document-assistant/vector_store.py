"""A tiny SQLite store for document hashes, chunks, and embedding vectors."""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from documents import TextChunk


@dataclass(frozen=True)
class StoredChunk:
    source: str
    number: int
    text: str
    embedding: list[float]


class VectorStore:
    """Store vectors locally in a single SQLite database file."""

    def __init__(self, database: Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS documents (source TEXT PRIMARY KEY, digest TEXT NOT NULL)")
            connection.execute("CREATE TABLE IF NOT EXISTS chunks (source TEXT NOT NULL, number INTEGER NOT NULL, text TEXT NOT NULL, embedding TEXT NOT NULL, PRIMARY KEY (source, number), FOREIGN KEY(source) REFERENCES documents(source) ON DELETE CASCADE)")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def digest_for(self, source: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute("SELECT digest FROM documents WHERE source = ?", (source,)).fetchone()
        return row[0] if row else None

    def replace_document(self, source: str, digest: str, chunks: list[tuple[TextChunk, list[float]]]) -> None:
        """Atomically replace one document and its embedded chunks."""
        with self._connect() as connection:
            connection.execute("INSERT INTO documents(source, digest) VALUES(?, ?) ON CONFLICT(source) DO UPDATE SET digest=excluded.digest", (source, digest))
            connection.execute("DELETE FROM chunks WHERE source = ?", (source,))
            connection.executemany(
                "INSERT INTO chunks(source, number, text, embedding) VALUES(?, ?, ?, ?)",
                [(source, chunk.number, chunk.text, json.dumps(vector, allow_nan=False)) for chunk, vector in chunks],
            )

    def all_chunks(self) -> list[StoredChunk]:
        with self._connect() as connection:
            rows = connection.execute("SELECT source, number, text, embedding FROM chunks ORDER BY source, number").fetchall()
        return [StoredChunk(source, number, text, json.loads(embedding)) for source, number, text, embedding in rows]

    def documents(self) -> list[tuple[str, int]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT documents.source, COUNT(chunks.number) FROM documents LEFT JOIN chunks USING(source) GROUP BY documents.source ORDER BY documents.source").fetchall()
        return [(source, count) for source, count in rows]
