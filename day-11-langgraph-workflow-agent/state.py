"""Pydantic workflow models and safe LangGraph state transitions."""

from __future__ import annotations

import json
import re
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ToolName = Literal["calculator", "document_search", "summarize", "memory_search", "memory_save"]
ApprovalStatus = Literal["not_required", "pending", "approved", "rejected"]


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    step_id: str = Field(min_length=1, max_length=80)
    description: str = Field(min_length=1, max_length=500)
    tool: ToolName
    arguments: dict[str, Any]
    requires_approval: bool = False

    @field_validator("arguments", mode="before")
    @classmethod
    def parse_json_arguments(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    @model_validator(mode="after")
    def require_approval_for_memory_writes(self) -> "PlanStep":
        if self.tool == "memory_save":
            self.requires_approval = True
        return self


class ExecutionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    step_id: str
    status: Literal["started", "completed", "failed", "retrying", "invalid_arguments", "approval_requested", "approval_rejected", "replanned"]
    detail: str = ""


class WorkflowState(BaseModel):
    """Validated persistent graph state; graph nodes operate on JSON-safe dicts."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(min_length=1, max_length=80)
    objective: str = Field(min_length=1, max_length=2000)
    plan: list[PlanStep] = Field(default_factory=list, max_length=30)
    current_step: int = 0
    completed_steps: list[str] = Field(default_factory=list)
    execution_history: list[ExecutionEvent] = Field(default_factory=list)
    retry_count: int = 0
    approval_status: ApprovalStatus = "not_required"
    pending_action: PlanStep | None = None
    final_result: str = ""
    error: str = ""
    execution_steps: int = 0
    replan_count: int = 0
    replan_requested: bool = False
    objective_complete: bool = False

    @model_validator(mode="after")
    def validate_invariants(self) -> "WorkflowState":
        ids = [step.step_id for step in self.plan]
        if len(ids) != len(set(ids)):
            raise ValueError("Workflow plan step IDs must be unique.")
        if not 0 <= self.current_step <= len(self.plan):
            raise ValueError("current_step must point within the plan or just beyond its last step.")
        if len(self.completed_steps) != len(set(self.completed_steps)):
            raise ValueError("completed_steps cannot contain duplicates.")
        if not 0 <= self.retry_count <= 2:
            raise ValueError("retry_count cannot exceed two retries.")
        if not 0 <= self.execution_steps <= 10:
            raise ValueError("execution_steps cannot exceed ten.")
        if not 0 <= self.replan_count <= 2:
            raise ValueError("replan_count cannot exceed two.")
        if self.approval_status == "pending" and self.pending_action is None:
            raise ValueError("A pending approval must include its proposed action.")
        if self.approval_status in {"not_required", "rejected"} and self.pending_action is not None:
            raise ValueError("pending_action is invalid after approval is not pending or accepted.")
        return self


class GraphState(TypedDict, total=False):
    workflow_id: str
    objective: str
    plan: list[dict[str, Any]]
    current_step: int
    completed_steps: list[str]
    execution_history: list[dict[str, Any]]
    retry_count: int
    approval_status: ApprovalStatus
    pending_action: dict[str, Any] | None
    final_result: str
    error: str
    execution_steps: int
    replan_count: int
    replan_requested: bool
    objective_complete: bool


class PlanResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[PlanStep] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def unique_steps(self) -> "PlanResponse":
        ids = [step.step_id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("Plan step IDs must be unique.")
        earlier: set[str] = set()
        for step in self.steps:
            for value in step.arguments.values():
                if isinstance(value, str):
                    for match in re.findall(r"\$\{([^}]{1,80})\}", value):
                        if match not in earlier:
                            raise ValueError("Step references must point to an earlier step.")
            earlier.add(step.step_id)
        return self


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    complete: bool
    reason: str = Field(min_length=1, max_length=1000)


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    approved: bool
    reason: str = Field(default="", max_length=500)


def validate_state(value: dict[str, Any] | WorkflowState) -> WorkflowState:
    if isinstance(value, WorkflowState):
        return value
    return WorkflowState.model_validate(value)


def state_patch(value: dict[str, Any] | WorkflowState, **updates: Any) -> dict[str, Any]:
    current = validate_state(value).model_dump(mode="json")
    current.update(updates)
    return WorkflowState.model_validate(current).model_dump(mode="json")
