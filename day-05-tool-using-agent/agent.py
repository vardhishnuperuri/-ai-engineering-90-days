"""Bounded Gemini function-calling agent for basic arithmetic."""

from dataclasses import dataclass
from typing import Any

from google.genai import types

from calculator import dispatch_tool

MAX_TURNS = 4


def generation_config() -> types.GenerateContentConfig:
    """Describe the sole calculator function Gemini may request."""
    declaration = types.FunctionDeclaration(
        name="calculate",
        description="Calculate one basic arithmetic operation on two numbers.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "operation": types.Schema(type=types.Type.STRING, enum=["add", "subtract", "multiply", "divide"]),
                "a": types.Schema(type=types.Type.NUMBER),
                "b": types.Schema(type=types.Type.NUMBER),
            },
            required=["operation", "a", "b"],
        ),
    )
    return types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=[declaration])],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO
            )
        ),
    )


@dataclass(frozen=True)
class AgentResult:
    answer: str
    error: str = ""


class CalculatorAgent:
    def __init__(self, client: Any, model: str = "gemini-3.5-flash-lite", max_turns: int = MAX_TURNS):
        if type(max_turns) is not int or not 1 <= max_turns <= 10:
            raise ValueError("max_turns must be between 1 and 10.")
        self.client = client
        self.model = model
        self.max_turns = max_turns
        self.config = generation_config()

    def ask(self, question: str) -> AgentResult:
        if not isinstance(question, str) or not question.strip():
            return AgentResult("Please enter a question.", "invalid question")
        conversation: list[Any] = [types.Content(role="user", parts=[types.Part(text=question.strip())])]
        try:
            for turn in range(self.max_turns):
                response = self.client.models.generate_content(
                    model=self.model, contents=conversation, config=self.config
                )
                calls = getattr(response, "function_calls", None) or []
                if not calls:
                    answer = getattr(response, "text", None)
                    if isinstance(answer, str) and answer.strip():
                        return AgentResult(answer.strip())
                    return AgentResult("Gemini returned an empty or malformed answer.", "malformed response")
                if turn == self.max_turns - 1:
                    return AgentResult("I reached the tool turn limit before Gemini finished.", "turn limit")
                candidates = getattr(response, "candidates", None) or []
                if not candidates or getattr(candidates[0], "content", None) is None:
                    return AgentResult("Gemini returned a malformed tool request.", "malformed response")
                conversation.append(candidates[0].content)
                replies = []
                for call in calls:
                    name = getattr(call, "name", None)
                    args = getattr(call, "args", None)
                    try:
                        payload = dispatch_tool(name, args)
                    except (TypeError, ValueError, OverflowError) as error:
                        payload = {"error": str(error)}
                    replies.append(types.Part.from_function_response(name=name or "unknown", response=payload))
                conversation.append(types.Content(role="user", parts=replies))
        except Exception:
            # SDK errors may include request details. Keep the user-facing message credential-safe.
            return AgentResult("Gemini request failed. Check the API settings or try again.", "API failure")
        return AgentResult("I reached the tool turn limit before Gemini finished.", "turn limit")
