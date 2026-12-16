"""A small Gemini agent that can call the three beginner tools.

Beginner overview:
1. The agent sends a question and the available tool descriptions to Gemini.
2. Gemini may ask to use a tool; this file checks the request before running it.
3. The tool result is sent back to Gemini, which can answer or request another
   tool. The loop stops after five Gemini requests.

Create ``MiniResearchAgent`` and call ``run("What is 12 * 8?")`` to try it.
The API key is loaded from the project-root ``.env`` file and is never printed.
Set ``GEMINI_MODEL`` in the environment or pass ``model=...`` to choose a model.
"""

import os
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from schemas import AgentResponse, ToolCall, ToolResult
from tools import calculate, get_current_date, search_wikipedia

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL = "gemini-2.0-flash"
_MAX_ITERATIONS = 5


def _make_generation_config() -> types.GenerateContentConfig:
    """Describe the three safe functions Gemini is allowed to request."""
    declarations = [
        types.FunctionDeclaration(
            name="calculate",
            description="Safely calculate a basic arithmetic expression.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "expression": types.Schema(
                        type=types.Type.STRING,
                        description="The arithmetic expression to calculate.",
                    )
                },
                required=["expression"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_wikipedia",
            description="Search Wikipedia for a topic and return a short summary.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="The topic to search for.",
                    )
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_current_date",
            description="Return today's date in the computer's local timezone.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={},
            ),
        ),
    ]
    return types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=declarations)],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO
            )
        ),
    )


class MiniResearchAgent:
    """Ask Gemini questions and safely run its requests for the three tools.

    Pass a fake client when testing so no real Gemini API requests are made.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        """Load project settings and prepare a Gemini client.

        ``model`` overrides ``GEMINI_MODEL``. A test client can be supplied to
        avoid needing a key or making network requests.
        """
        load_dotenv(dotenv_path=_PROJECT_ROOT / ".env")

        configured_model = (
            model if model is not None else os.getenv("GEMINI_MODEL", _DEFAULT_MODEL)
        )
        if not isinstance(configured_model, str) or not configured_model.strip():
            raise ValueError("The Gemini model name cannot be blank.")
        self.model = configured_model.strip()

        if client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key or not api_key.strip():
                raise RuntimeError(
                    "GEMINI_API_KEY is missing. Add it to the project-root .env file."
                )
            self.client = genai.Client(api_key=api_key.strip())
        else:
            self.client = client

        self._generation_config = _make_generation_config()

    def _execute_tool(self, call: ToolCall) -> ToolResult:
        """Run a validated tool request and turn expected tool errors into results."""
        try:
            if call.tool_name == "calculate":
                result = calculate(**call.arguments)
            elif call.tool_name == "search_wikipedia":
                result = search_wikipedia(**call.arguments)
            else:
                result = get_current_date()
        except (RuntimeError, ValueError, ZeroDivisionError) as error:
            return ToolResult(status="error", error=str(error))
        return ToolResult(status="success", result=result)

    @staticmethod
    def _error_response(message: str, tools_used: List[str]) -> AgentResponse:
        """Build a user-facing answer for a problem that stopped the agent."""
        return AgentResponse(
            final_answer=message,
            tools_used=tools_used,
        )

    def run(self, prompt: str) -> AgentResponse:
        """Answer a question, making no more than five Gemini requests.

        Tool names and arguments are validated before execution. If Gemini
        returns an invalid request or the API fails, the method returns a clear
        answer instead of crashing or running an unapproved function.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a question for the research agent.")

        conversation: List[Any] = [
            types.Content(
                role="user",
                parts=[types.Part(text=prompt.strip())],
            )
        ]
        tools_used: List[str] = []

        for _ in range(_MAX_ITERATIONS):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=conversation,
                    config=self._generation_config,
                )
            except errors.APIError as error:
                return self._error_response(
                    "Gemini request failed (HTTP {0}). Check the API settings "
                    "or try again.".format(error.code),
                    tools_used,
                )
            except (ConnectionError, TimeoutError, OSError):
                return self._error_response(
                    "Could not connect to Gemini. Check the network and try again.",
                    tools_used,
                )

            function_calls = response.function_calls or []
            if not function_calls:
                answer = response.text
                if isinstance(answer, str) and answer.strip():
                    return AgentResponse(
                        final_answer=answer.strip(),
                        tools_used=tools_used,
                    )
                return self._error_response(
                    "Gemini returned an empty answer. Please try again.",
                    tools_used,
                )

            candidates = response.candidates or []
            if not candidates or candidates[0].content is None:
                return self._error_response(
                    "Gemini returned a tool request without its conversation data.",
                    tools_used,
                )
            conversation.append(candidates[0].content)

            function_responses: List[types.Part] = []
            for function_call in function_calls:
                name = getattr(function_call, "name", None)
                arguments = getattr(function_call, "args", None)
                if not isinstance(name, str) or not name:
                    return self._error_response(
                        "Gemini returned a tool request without a valid tool name.",
                        tools_used,
                    )

                try:
                    tool_call = ToolCall(
                        tool_name=name,
                        arguments=arguments if arguments is not None else {},
                    )
                except ValidationError:
                    return self._error_response(
                        "Gemini requested an unknown tool or supplied invalid "
                        "arguments. No tool was run.",
                        tools_used,
                    )

                if tool_call.tool_name not in tools_used:
                    tools_used.append(tool_call.tool_name)
                tool_result = self._execute_tool(tool_call)
                function_responses.append(
                    types.Part.from_function_response(
                        name=tool_call.tool_name,
                        response=tool_result.model_dump(mode="json"),
                    )
                )

            conversation.append(
                types.Content(role="user", parts=function_responses)
            )

        return self._error_response(
            "I reached the five-request tool limit before Gemini finished its answer.",
            tools_used,
        )
