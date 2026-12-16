"""Focused validation tests for the beginner agent's Pydantic schemas."""

import unittest

from pydantic import ValidationError

from schemas import AgentResponse, ToolCall, ToolResult


class ToolCallTests(unittest.TestCase):
    def test_accepts_each_implemented_tool(self) -> None:
        self.assertEqual(
            ToolCall(
                tool_name="calculate",
                arguments={"expression": "2 + 3"},
            ).tool_name,
            "calculate",
        )
        self.assertEqual(
            ToolCall(
                tool_name="search_wikipedia",
                arguments={"query": "Ada Lovelace"},
            ).tool_name,
            "search_wikipedia",
        )
        self.assertEqual(
            ToolCall(tool_name="get_current_date", arguments={}).arguments,
            {},
        )

    def test_rejects_unknown_tool_and_invalid_arguments(self) -> None:
        invalid_calls = (
            {"tool_name": "run_code", "arguments": {}},
            {"tool_name": "calculate", "arguments": {"query": "2 + 3"}},
            {"tool_name": "search_wikipedia", "arguments": {"query": "  "}},
            {
                "tool_name": "get_current_date",
                "arguments": {"timezone": "UTC"},
            },
            {"tool_name": "calculate", "arguments": {"expression": 3}},
        )
        for data in invalid_calls:
            with self.subTest(data=data):
                with self.assertRaises(ValidationError):
                    ToolCall.model_validate(data)


class ToolResultTests(unittest.TestCase):
    def test_accepts_success_and_error_results(self) -> None:
        success = ToolResult.model_validate_json(
            '{"status":"success","result":5,"error":null}'
        )
        failure = ToolResult.model_validate(
            {"status": "error", "result": None, "error": "Cannot divide by zero."}
        )
        self.assertEqual(success.result, 5)
        self.assertEqual(failure.status, "error")

    def test_rejects_inconsistent_status_details(self) -> None:
        invalid_results = (
            {"status": "success", "result": None, "error": None},
            {"status": "success", "result": 5, "error": "unexpected"},
            {"status": "error", "result": 5, "error": "failed"},
            {"status": "error", "result": None, "error": "  "},
        )
        for data in invalid_results:
            with self.subTest(data=data):
                with self.assertRaises(ValidationError):
                    ToolResult.model_validate(data)


class AgentResponseTests(unittest.TestCase):
    def test_accepts_answer_with_implemented_tools(self) -> None:
        response = AgentResponse.model_validate_json(
            '{"final_answer":"The result is 5.","tools_used":["calculate"]}'
        )
        self.assertEqual(response.tools_used, ["calculate"])

    def test_rejects_blank_answer_and_unknown_tool(self) -> None:
        invalid_responses = (
            {"final_answer": " ", "tools_used": []},
            {"final_answer": "Done.", "tools_used": ["run_code"]},
        )
        for data in invalid_responses:
            with self.subTest(data=data):
                with self.assertRaises(ValidationError):
                    AgentResponse.model_validate(data)


if __name__ == "__main__":
    unittest.main()
