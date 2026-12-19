"""Small in-memory vector index."""
from math import hypot

from google import genai

from chunker import Chunk
from embeddings import RagError, embed


def cosine(a: list[float], b: list[float]) -> float:
    """Measure alignment independently of vector length."""
    if len(a) != len(b):
        raise RagError("Embedding dimensions differ.")
    norm = hypot(*a) * hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class Retriever:
    """Embed the corpus once and scan it for each question."""

    def __init__(self, client: genai.Client, chunks: list[Chunk]) -> None:
        self.client = client
        self.index = [(chunk, embed(client, chunk.text)) for chunk in chunks]

    def search(self, question: str, k: int = 3, threshold: float = 0.3) -> list[Chunk]:
        if not self.index or not question.strip() or k <= 0:
            return []
        query = embed(self.client, question, query=True)
        scores = [(cosine(query, vector), chunk) for chunk, vector in self.index]
        scores.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for score, chunk in scores[:k] if score >= threshold]
