"""Pydantic records exchanged by the persistent memory components."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MemoryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: int
    key: str = Field(min_length=1, max_length=80)
    fact: str = Field(min_length=1, max_length=600)
    created_at: datetime
    updated_at: datetime


class ConversationMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    role: Literal["user", "model"]
    content: str = Field(min_length=1, max_length=6000)
    created_at: datetime


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str
    memories: list[MemoryRecord] = Field(default_factory=list)
    error: str = ""
