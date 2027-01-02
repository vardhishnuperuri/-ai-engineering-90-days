"""Bounded and observable execution state transitions."""

from __future__ import annotations

from models import AgentState, ExecutionPlan, PlannedTask, StateEvent, TaskRecord


def install_plan(state: AgentState, plan: ExecutionPlan) -> list[PlannedTask]:
    known = {task.task_id for task in state.tasks}
    fresh = []
    for task in plan.tasks:
        if task.task_id not in known:
            state.tasks.append(TaskRecord(task_id=task.task_id, description=task.description, tool=task.tool))
            known.add(task.task_id)
        else:
            record = task_record(state, task.task_id)
            if record.status != "completed":
                record.description = task.description
                record.tool = task.tool
                record.status = "pending"
        fresh.append(task)
    return fresh


def record_event(state: AgentState, task: PlannedTask, status: str, detail: str = "") -> None:
    state.history.append(StateEvent(step=state.execution_steps, task_id=task.task_id, tool=task.tool, status=status, detail=detail[:300]))


def task_record(state: AgentState, task_id: str) -> TaskRecord:
    for task in state.tasks:
        if task.task_id == task_id:
            return task
    raise ValueError("Task state was not initialized.")
