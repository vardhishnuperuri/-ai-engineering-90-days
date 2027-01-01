"""Cosine similarity search over locally stored embeddings."""

import math
from dataclasses import dataclass
from typing import Any

from embeddings import RagError, embed_text
from vector_store import StoredChunk, VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    number: int
    text: str
    score: float


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise RagError("Embedding dimensions differ.")
    if not left:
        return 0.0
    if not all(math.isfinite(value) for value in left + right):
        raise RagError("Embedding contains a non-finite value.")
    denominator = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right)) / denominator if denominator else 0.0


class Retriever:
    def __init__(self, client: Any, store: VectorStore):
        self.client = client
        self.store = store

    def search(self, question: str, *, limit: int = 4, threshold: float = 0.30) -> list[RetrievedChunk]:
        if not isinstance(question, str) or not question.strip() or limit <= 0:
            return []
        chunks = self.store.all_chunks()
        if not chunks:
            return []
        query = embed_text(self.client, question, query=True)
        ranked = [(cosine_similarity(query, chunk.embedding), chunk) for chunk in chunks]
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [RetrievedChunk(chunk.source, chunk.number, chunk.text, score) for score, chunk in ranked[:limit] if score >= threshold]
