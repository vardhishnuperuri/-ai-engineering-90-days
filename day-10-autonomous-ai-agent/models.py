"""Pydantic models for autonomous plans, state, evaluations, and results."""

from __future__ import annotations

import re
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ToolName = Literal["calculator", "document_search", "summarizer", "memory_search", "memory_save", "task_status"]


class PlannedTask(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    task_id: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=500)
    tool: ToolName
    arguments: dict[str, Any]

    @field_validator("arguments", mode="before")
    @classmethod
    def parse_json_arguments(cls, value: Any) -> Any:
        # Gemini gets a compact schema with arguments as JSON text. Local callers
        # may still provide a dictionary, and both forms are validated here.
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    objective: str = Field(min_length=1, max_length=2000)
    tasks: list[PlannedTask] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def check_unique_ids_and_prior_references(self) -> "ExecutionPlan":
        prior = set()
        for task in self.tasks:
            if task.task_id in prior:
                raise ValueError("Plan task IDs must be unique.")
            for value in task.arguments.values():
                if isinstance(value, str):
                    for ref in re.findall(r"\$\{([^}]{1,80})\}", value):
                        if ref not in prior:
                            raise ValueError("Plan references must point to an earlier task.")
            prior.add(task.task_id)
        return self


class TaskRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    description: str
    tool: ToolName
    status: Literal["pending", "running", "completed", "failed", "not_run"] = "pending"
    attempts: int = 0
    result: str = ""
    error: str = ""


class StateEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int
    task_id: str
    tool: ToolName
    status: Literal["started", "retrying", "completed", "failed", "replanned", "step_limit"]
    detail: str = ""


class AgentState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str
    memories: list[str] = Field(default_factory=list)
    tasks: list[TaskRecord] = Field(default_factory=list)
    history: list[StateEvent] = Field(default_factory=list)
    execution_steps: int = 0
    replans: int = 0
    objective_complete: bool = False
    completion_reason: str = "Not evaluated yet."
    step_limit_reached: bool = False


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    complete: bool
    reason: str = Field(min_length=1, max_length=1000)


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    success: bool
    output: str = ""
    error: str = ""


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str
    state: AgentState
    error: str = ""
