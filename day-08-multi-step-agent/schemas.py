"""Validated data models for plans, execution state, and agent results."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ToolName = Literal["calculator", "text_search", "summarizer", "task_status"]
_REFERENCE = re.compile(r"\$\{([a-zA-Z][a-zA-Z0-9_-]{0,39})\}")


class PlannedTask(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]{0,39}$")
    description: str = Field(min_length=1, max_length=500)
    tool: ToolName
    arguments: dict[str, Any]


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    objective: str = Field(min_length=1, max_length=2000)
    tasks: list[PlannedTask] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def check_task_ids_and_references(self) -> "ExecutionPlan":
        prior: set[str] = set()
        for task in self.tasks:
            if task.task_id in prior:
                raise ValueError("Task IDs must be unique.")
            for value in task.arguments.values():
                if isinstance(value, str):
                    for referenced in _REFERENCE.findall(value):
                        if referenced not in prior:
                            raise ValueError("Task references must point to an earlier task.")
            prior.add(task.task_id)
        return self


class TaskState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    description: str
    tool: ToolName
    status: Literal["pending", "running", "completed", "failed", "not_run"] = "pending"
    attempts: int = 0
    result: str = ""
    error: str = ""


class ExecutionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int
    task_id: str
    attempt: int
    status: Literal["started", "retrying", "completed", "failed", "step_limit"]
    detail: str = ""


class AgentState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str
    tasks: list[TaskState]
    history: list[ExecutionEvent] = Field(default_factory=list)
    execution_steps: int = 0
    step_limit_reached: bool = False


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    state: AgentState
    error: str = ""
