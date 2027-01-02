"""Bounded autonomous planning, execution, evaluation, and recovery loop."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

from executor import Executor
from memory import MemoryError, MemoryStore
from models import AgentResult, AgentState, ExecutionPlan, PlannedTask
from planner import Evaluator, Planner, PlanningError
from state import install_plan, record_event, task_record

MAX_EXECUTION_STEPS = 10
MAX_RETRIES = 2
MAX_REPLANS = 2


class AutonomousAgent:
    def __init__(self, client, model: str, memory: MemoryStore, documents_dir: str | Path,
                 approve_memory_save: Callable[[str, str], bool] | None = None,
                 max_steps: int = MAX_EXECUTION_STEPS, max_retries: int = MAX_RETRIES,
                 max_replans: int = MAX_REPLANS):
        if type(max_steps) is not int or not 1 <= max_steps <= MAX_EXECUTION_STEPS:
            raise ValueError("max_steps must be between 1 and 10.")
        if type(max_retries) is not int or not 0 <= max_retries <= MAX_RETRIES:
            raise ValueError("max_retries must be between 0 and 2.")
        if type(max_replans) is not int or not 0 <= max_replans <= MAX_REPLANS:
            raise ValueError("max_replans must be between 0 and 2.")
        self.model = model
        self.memory = memory
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.max_replans = max_replans
        self.planner = Planner(client, model)
        self.evaluator = Evaluator(client, model)
        self.executor = Executor(memory, documents_dir, approve_memory_save)
        self._stage = "initialization"
        self._diagnostic = ""

    def _run(self, objective: str, state: AgentState) -> None:
        self._stage = "long-term memory retrieval"
        saved_memories = [f"{item.key}: {item.fact}" for item in self.memory.search(objective)]
        state.memories = saved_memories
        self._stage = "Gemini planning"
        active_plan = self.planner.create_plan(objective, saved_memories)
        queue = install_plan(state, active_plan)
        attempts: dict[str, int] = defaultdict(int)
        results: dict[str, str] = {}
        approval_denied = False
        for task in state.tasks:
            if task.status == "completed":
                results[task.task_id] = task.result

        while True:
            replan_reason = ""
            for planned in queue:
                record = task_record(state, planned.task_id)
                if record.status == "completed" or attempts[planned.task_id] >= self.max_retries + 1:
                    continue
                while attempts[planned.task_id] < self.max_retries + 1 and state.execution_steps < self.max_steps:
                    self._stage = f"tool execution for task {planned.task_id} ({planned.tool})"
                    state.execution_steps += 1
                    attempts[planned.task_id] += 1
                    record.status = "running"
                    record.attempts = attempts[planned.task_id]
                    record_event(state, planned, "started")
                    outcome = self.executor.execute(planned, state, results)
                    if outcome.success:
                        record.status = "completed"
                        record.result = outcome.output
                        record.error = ""
                        results[planned.task_id] = outcome.output
                        record_event(state, planned, "completed", outcome.output)
                        break
                    record.error = outcome.error
                    if "not approved by the user" in outcome.error:
                        record.status = "failed"
                        record_event(state, planned, "failed", outcome.error)
                        approval_denied = True
                        break
                    if attempts[planned.task_id] < self.max_retries + 1 and state.execution_steps < self.max_steps:
                        record_event(state, planned, "retrying", outcome.error)
                        continue
                    record.status = "failed"
                    record_event(state, planned, "failed", outcome.error)
                    replan_reason = f"Task {planned.task_id} failed after {attempts[planned.task_id]} attempts: {outcome.error}"
                    break
                if state.execution_steps >= self.max_steps:
                    state.step_limit_reached = True
                    if record.status not in {"completed", "failed"}:
                        record.status = "not_run"
                    for unrun in queue[queue.index(planned) + 1:]:
                        unrun_record = task_record(state, unrun.task_id)
                        if unrun_record.status == "pending":
                            unrun_record.status = "not_run"
                    break
                if replan_reason:
                    break

            if replan_reason and not approval_denied and state.replans < self.max_replans and state.execution_steps < self.max_steps:
                state.replans += 1
                self._stage = "Gemini replanning"
                try:
                    active_plan = self.planner.replan(objective, state, replan_reason, saved_memories)
                except PlanningError as exception:
                    self._diagnostic = str(exception)
                    state.completion_reason = "Objective remains incomplete; " + self._diagnostic
                    break
                queue = install_plan(state, active_plan)
                queue = [task for task in queue if task_record(state, task.task_id).status != "completed" and attempts[task.task_id] < self.max_retries + 1]
                if not queue:
                    state.completion_reason = "Objective remains incomplete; the replan had no executable new tasks."
                    break
                for task in queue:
                    record_event(state, task, "replanned", replan_reason)
                continue

            try:
                self._stage = "Gemini completion evaluation"
                evaluation = self.evaluator.evaluate(objective, state)
                state.objective_complete = evaluation.complete
                state.completion_reason = evaluation.reason
                self._diagnostic = ""
            except PlanningError as exception:
                state.objective_complete = False
                self._diagnostic = str(exception)
                state.completion_reason = self._diagnostic

            if approval_denied:
                state.objective_complete = False
                state.completion_reason = "A requested memory save was not approved, so no memory was written."
            if state.objective_complete or approval_denied or state.replans >= self.max_replans or state.execution_steps >= self.max_steps:
                break
            if not replan_reason:
                replan_reason = state.completion_reason
            state.replans += 1
            self._stage = "Gemini replanning"
            try:
                active_plan = self.planner.replan(objective, state, replan_reason, saved_memories)
            except PlanningError as exception:
                self._diagnostic = str(exception)
                state.completion_reason = "Objective remains incomplete; " + self._diagnostic
                break
            queue = install_plan(state, active_plan)
            queue = [task for task in queue if task_record(state, task.task_id).status != "completed" and attempts[task.task_id] < self.max_retries + 1]
            if not queue:
                state.completion_reason = "Objective remains incomplete; the replan had no executable new tasks."
                break
            for task in queue:
                record_event(state, task, "replanned", replan_reason)

        if state.execution_steps >= self.max_steps and not state.objective_complete:
            state.step_limit_reached = True
            state.completion_reason = "Execution stopped at the 10-step limit before the objective was verified complete."

    def run(self, objective: str) -> AgentResult:
        if not isinstance(objective, str) or not objective.strip():
            return AgentResult(answer="Please provide an objective.", state=AgentState(objective=""), error="empty objective")
        objective = objective.strip()
        if len(objective) > 2000:
            return AgentResult(answer="Keep the objective under 2,000 characters.", state=AgentState(objective=objective[:2000]), error="objective too long")
        state = AgentState(objective=objective)
        self._diagnostic = ""
        try:
            self._run(objective, state)
        except Exception as exception:
            if isinstance(exception, (PlanningError, MemoryError)):
                self._diagnostic = str(exception)
            else:
                self._diagnostic = f"{self._stage} failed ({type(exception).__name__}). Raw exception details were withheld."
            state.objective_complete = False
            state.completion_reason = self._diagnostic
        error = self._diagnostic
        try:
            self._stage = "Gemini final response generation"
            answer = self.evaluator.final_response(objective, state)
        except PlanningError as exception:
            answer = ("Objective completed. " if state.objective_complete else "Objective incomplete. ") + state.completion_reason
            error = error or str(exception)
        try:
            self._stage = "saving execution history"
            self.memory.save_run(objective, state.model_dump_json(), answer)
        except MemoryError:
            error = error or "Could not save execution history to SQLite."
            answer += "\n(Local execution history could not be saved.)"
        return AgentResult(answer=answer, state=state, error=error)
