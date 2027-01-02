"""Structured Gemini plan generation and bounded replanning."""

from __future__ import annotations

import json
import re
from typing import Any

from google.genai.errors import APIError
from pydantic import ValidationError

from models import AgentState, Evaluation, ExecutionPlan

PLAN_RULES = """You plan objective-oriented work using only the listed tools. Return a compact
ordered plan as structured JSON. Tool names and exact argument shapes:
- calculator: {operation: add|subtract|multiply|divide, a: number, b: number}
- document_search: {query: string, filename: .txt filename or null}
- summarizer: {text: string}
- memory_search: {query: string}
- memory_save: {key: string, fact: string}; request this only when the user objective
  explicitly asks to remember/store a useful fact; the application will ask approval.
- task_status: {task_id: earlier task ID or null}
Arguments must be concrete. A text argument can refer to a previous task result as
${task_id}. The arguments field in each task must be a JSON-encoded object string,
for example "{\"operation\":\"add\",\"a\":2,\"b\":3}". Never create shell,
Python, web, or other unsupported tool calls."""

PLAN_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "objective": {"type": "string"},
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "description": {"type": "string"},
                    "tool": {"type": "string", "enum": ["calculator", "document_search", "summarizer", "memory_search", "memory_save", "task_status"]},
                    "arguments": {"type": "string"},
                },
                "required": ["task_id", "description", "tool", "arguments"],
            },
        },
    },
    "required": ["objective", "tasks"],
}

EVALUATION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"complete": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["complete", "reason"],
}


class PlanningError(RuntimeError):
    """Safe failure for invalid or unavailable Gemini planning responses."""


def _safe_gemini_failure(stage: str, error: Exception) -> str:
    """Report provider status or exception class without exposing raw payloads."""
    if isinstance(error, APIError):
        code = int(error.code or 0)
        status = getattr(error, "status", "")
        safe_status = status if isinstance(status, str) and re.fullmatch(r"[A-Z0-9_]{1,80}", status) else ""
        guidance = {
            400: "The request was rejected; check response schema and request fields.",
            403: "Access was denied; check API permissions.",
            404: "The configured model or endpoint was not found.",
            429: "Quota or rate limit was reached.",
            500: "The provider reported an internal error.",
        }.get(code, "Check Gemini API configuration and availability.")
        label = f" {safe_status}" if safe_status else ""
        detail = _safe_provider_message(getattr(error, "message", None))
        suffix = f" Provider detail: {detail}" if detail else ""
        return f"Gemini {stage} failed (HTTP {code}{label}). {guidance}{suffix}"
    name = type(error).__name__
    lowered = name.casefold()
    if any(marker in lowered for marker in ("timeout", "connecterror", "networkerror", "readerror", "writeerror")):
        return f"Gemini {stage} failed: network or timeout error ({name}). Check the connection."
    return f"Gemini {stage} failed ({name}). Check model and SDK configuration."


def _safe_provider_message(value: Any) -> str:
    """Bound provider detail and remove common credential forms before display."""
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())
    text = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[redacted key]", text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*", r"\1[redacted]", text)
    text = re.sub(
        r"(?i)(api[_ -]?key|authorization|access[_ -]?token|token|password|secret)\s*([:=])\s*([^\s,;\]}]+)",
        r"\1\2[redacted]",
        text,
    )
    text = re.sub(
        r"(?i)\b(api[_ -]?key|authorization|access[_ -]?token|token|password|passcode|secret|credential|private[_ -]?key)\b[^.!?]{0,120}",
        r"\1 [redacted]",
        text,
    )
    return text[:240]


class Planner:
    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model

    def _generate(self, prompt: str, schema: dict, stage: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"system_instruction": PLAN_RULES, "response_mime_type": "application/json", "response_json_schema": schema},
            )
        except Exception as error:
            raise PlanningError(_safe_gemini_failure(stage, error)) from None
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise PlanningError(f"Gemini {stage} returned an empty structured response.")
        return text

    @staticmethod
    def _parse_plan(text: str, stage: str) -> ExecutionPlan:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            raise PlanningError(f"Gemini {stage} returned malformed JSON.") from None
        try:
            return ExecutionPlan.model_validate(payload)
        except ValidationError as error:
            # Keep only field locations and Pydantic error kinds. Do not include
            # model output values, which could contain user-provided sensitive data.
            paths = []
            for issue in error.errors(include_input=False, include_url=False)[:4]:
                location = ".".join(str(part) for part in issue.get("loc", ())) or "response"
                kind = issue.get("type", "invalid")
                if re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", location) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", kind):
                    paths.append(f"{location} ({kind})")
            suffix = ": " + ", ".join(paths) if paths else ""
            raise PlanningError(f"Gemini {stage} response failed local Pydantic validation{suffix}.") from None

    def create_plan(self, objective: str, memories: list[str]) -> ExecutionPlan:
        prompt = json.dumps({"objective": objective, "relevant_memories": memories}, ensure_ascii=False)
        plan = self._parse_plan(self._generate(prompt, PLAN_RESPONSE_SCHEMA, "planning"), "planning")
        return plan.model_copy(update={"objective": objective})

    def replan(self, objective: str, state: AgentState, reason: str, memories: list[str]) -> ExecutionPlan:
        prompt = json.dumps(
            {"objective": objective, "replan_reason": reason, "completed_tasks": [task.model_dump() for task in state.tasks if task.status == "completed"],
             "failed_tasks": [task.model_dump() for task in state.tasks if task.status == "failed"], "remaining_step_budget": max(0, 10 - state.execution_steps),
             "relevant_memories": memories}, ensure_ascii=False
        )
        plan = self._parse_plan(self._generate(prompt, PLAN_RESPONSE_SCHEMA, "replanning"), "replanning")
        return plan.model_copy(update={"objective": objective})


class Evaluator:
    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model

    def evaluate(self, objective: str, state: AgentState) -> Evaluation:
        prompt = json.dumps({"objective": objective, "execution_state": state.model_dump()}, ensure_ascii=False)
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"system_instruction": "Judge only whether the objective is supported by completed task results. Return complete=true only when evidence is sufficient. Return a concise reason.",
                        "response_mime_type": "application/json", "response_json_schema": EVALUATION_RESPONSE_SCHEMA},
            )
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty evaluation")
            return Evaluation.model_validate_json(text)
        except Exception as error:
            if isinstance(error, (ValidationError, ValueError)):
                raise PlanningError("Gemini completion evaluation returned invalid JSON or an invalid result.") from None
            raise PlanningError(_safe_gemini_failure("completion evaluation", error)) from None

    def final_response(self, objective: str, state: AgentState) -> str:
        prompt = json.dumps({"objective": objective, "verified_complete": state.objective_complete,
                             "completion_reason": state.completion_reason, "execution_state": state.model_dump()}, ensure_ascii=False)
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={"system_instruction": "Report the result clearly and accurately. State explicitly when the objective is incomplete. Use only completed results and never imply failed tasks succeeded."},
            )
        except Exception as error:
            raise PlanningError(_safe_gemini_failure("final response generation", error)) from None
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise PlanningError("Gemini final response generation returned an empty response.")
        return text.strip()
