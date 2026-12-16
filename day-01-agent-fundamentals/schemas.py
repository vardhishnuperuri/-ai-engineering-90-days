"""Pydantic data shapes for requests, results, and answers from the agent.

The examples below show how each schema looks when sent as JSON:

ToolCall:
    {"tool_name": "calculate", "arguments": {"expression": "2 + 3"}}
ToolResult:
    {"status": "success", "result": 5, "error": null}
AgentResponse:
    {"final_answer": "The result is 5.", "tools_used": ["calculate"]}
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, model_validator

ToolName = Literal["calculate", "search_wikipedia", "get_current_date"]


class ToolCall(BaseModel):
    """Describe a request to one of the three tools.

    For example:
    ``{"tool_name": "search_wikipedia", "arguments": {"query": "Ada Lovelace"}}``

    The argument keys match each function: ``calculate`` needs ``expression``,
    ``search_wikipedia`` needs ``query``, and ``get_current_date`` needs none.
    """

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    tool_name: ToolName
    arguments: Dict[str, Any]

    @model_validator(mode="after")
    def validate_tool_arguments(self) -> "ToolCall":
        """Check that the selected tool received exactly the inputs it needs."""
        expected_arguments = {
            "calculate": ("expression",),
            "search_wikipedia": ("query",),
            "get_current_date": (),
        }[self.tool_name]

        if set(self.arguments) != set(expected_arguments):
            expected = ", ".join(expected_arguments) or "no arguments"
            raise ValueError(
                "{0} requires exactly: {1}.".format(self.tool_name, expected)
            )

        for name in expected_arguments:
            value = self.arguments[name]
            if not isinstance(value, str):
                raise ValueError("{0} must be text.".format(name))
            if not value.strip():
                raise ValueError("{0} cannot be blank.".format(name))
        return self


class ToolResult(BaseModel):
    """Record whether a tool worked, what it returned, or why it failed.

    A successful result looks like
    ``{"status": "success", "result": 5, "error": null}``.
    A failure looks like
    ``{"status": "error", "result": null, "error": "Cannot divide by zero."}``.
    """

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    status: Literal["success", "error"]
    result: Optional[Any] = None
    error: Optional[str] = None

    @model_validator(mode="after")
    def validate_status_details(self) -> "ToolResult":
        """Make sure result and error fields agree with the execution status."""
        if self.status == "success":
            if self.result is None:
                raise ValueError("A successful tool result must include a result.")
            if self.error is not None:
                raise ValueError("A successful tool result cannot include an error.")
        else:
            if self.result is not None:
                raise ValueError("A failed tool result cannot include a result.")
            if self.error is None or not self.error.strip():
                raise ValueError("A failed tool result must include an error message.")
        return self


class AgentResponse(BaseModel):
    """Hold the answer shown to the user and names of tools used to create it.

    For example:
    ``{"final_answer": "Ada Lovelace was a mathematician.", "tools_used": ["search_wikipedia"]}``
    """

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    final_answer: str
    tools_used: List[ToolName]

    @model_validator(mode="after")
    def validate_final_answer(self) -> "AgentResponse":
        """Require the agent to provide a useful, non-blank final answer."""
        if not self.final_answer.strip():
            raise ValueError("The final answer cannot be blank.")
        return self
