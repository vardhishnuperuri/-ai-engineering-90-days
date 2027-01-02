"""Coordinates retrieval and long-term fact management."""

from database import MemoryDatabase
from long_term_memory import LongTermMemory
from memory_retrieval import MemoryRetrieval
from models import MemoryRecord


class MemoryManager:
    def __init__(self, database: MemoryDatabase, retrieval_limit: int = 5):
        self.database = database
        self.long_term = LongTermMemory(database)
        self.retrieval = MemoryRetrieval(self.long_term, retrieval_limit)

    def relevant(self, query: str) -> list[MemoryRecord]:
        return self.retrieval.retrieve(query)

    def learn_from(self, user_text: str) -> str | None:
        return self.long_term.extract_and_save(user_text)

    def all(self) -> list[MemoryRecord]:
        return self.long_term.all()

    def delete(self, memory_id: int) -> bool:
        return self.long_term.delete(memory_id)
