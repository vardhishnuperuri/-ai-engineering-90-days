"""Explainable lightweight keyword matching for locally stored memories."""

from __future__ import annotations

import re

from long_term_memory import LongTermMemory
from models import MemoryRecord

_STOP_WORDS = {"a", "an", "and", "are", "do", "does", "for", "how", "i", "is", "it", "me", "my", "of", "the", "to", "what", "when", "where", "which", "who", "why", "you"}
_ALIASES = {"favourite": "favorite", "preferred": "favorite", "prefer": "favorite", "languages": "language", "projects": "project"}


def _terms(text: str) -> set[str]:
    return {_ALIASES.get(word, word) for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) > 1 and word not in _STOP_WORDS}


class MemoryRetrieval:
    def __init__(self, long_term: LongTermMemory, limit: int = 5):
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Retrieval limit must be between 1 and 20.")
        self.long_term = long_term
        self.limit = limit

    def retrieve(self, query: str) -> list[MemoryRecord]:
        terms = _terms(query)
        if not terms:
            return []
        ranked = []
        for memory in self.long_term.all():
            memory_terms = _terms(memory.key.replace("_", " ") + " " + memory.fact)
            overlap = terms & memory_terms
            if overlap:
                ranked.append((len(overlap) / len(terms), len(overlap), memory.updated_at, memory))
        ranked.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
        return [row[3] for row in ranked[:self.limit]]
