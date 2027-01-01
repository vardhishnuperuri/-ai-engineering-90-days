"""Explainable keyword retrieval for a small set of persistent facts."""

import re

from memory_store import Memory, MemoryStore, MemoryStoreError

_STOP_WORDS = {"a", "an", "and", "are", "do", "does", "for", "how", "i", "is", "it", "me", "my", "of", "the", "to", "what", "when", "where", "which", "who", "why", "you"}
_ALIASES = {"favourite": "favorite", "preferred": "favorite", "prefer": "favorite", "languages": "language"}


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return {_ALIASES.get(word, word) for word in words if len(word) > 1 and word not in _STOP_WORDS}


class MemoryRetrieval:
    def __init__(self, store: MemoryStore, limit: int = 5):
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Retrieval limit must be between 1 and 20.")
        self.store = store
        self.limit = limit

    def retrieve(self, question: str) -> list[Memory]:
        query_terms = _terms(question)
        if not query_terms:
            return []
        try:
            memories = self.store.all()
        except MemoryStoreError:
            raise
        ranked = []
        for memory in memories:
            memory_terms = _terms(memory.key.replace("_", " ") + " " + memory.fact)
            overlap = query_terms & memory_terms
            if overlap:
                ranked.append((len(overlap) / len(query_terms), len(overlap), memory.updated_at, memory))
        ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in ranked[:self.limit]]
