"""Quota-free tests for Gemini request handling and validated tool execution."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from google.genai import errors, types

from agent import MiniResearchAgent


class FakeModels:
    """Return prepared SDK responses instead of contacting the Gemini API."""

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate_content(self, **request):
        self.requests.append(request)
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


def function_call_response(name, arguments):
    """Build a Gemini-shaped response containing one requested tool call."""
    function_call = types.FunctionCall(name=name, args=arguments)
    content = types.Content(
        role="model",
        parts=[types.Part(function_call=function_call)],
    )
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content)]
    )


def text_response(text):
    """Build a Gemini-shaped response containing a final text answer."""
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content)]
    )


class MiniResearchAgentTests(unittest.TestCase):
    def make_agent(self, responses, model="test-model"):
        client = FakeClient(responses)
        project_root = Path(__file__).resolve().parent.parent
        with patch("agent.load_dotenv") as load_dotenv:
            agent = MiniResearchAgent(model=model, client=client)
        load_dotenv.assert_called_once_with(dotenv_path=project_root / ".env")
        return agent, client.models

    def test_returns_a_direct_model_answer(self):
        agent, fake_models = self.make_agent([text_response("Hello!")])

        result = agent.run("Say hello.")

        self.assertEqual(result.final_answer, "Hello!")
        self.assertEqual(result.tools_used, [])
        self.assertEqual(len(fake_models.requests), 1)
        self.assertEqual(fake_models.requests[0]["model"], "test-model")
        config = fake_models.requests[0]["config"]
        declared_tools = {
            declaration.name for declaration in config.tools[0].function_declarations
        }
        self.assertEqual(
            declared_tools,
            {"calculate", "search_wikipedia", "get_current_date"},
        )

    def test_executes_a_validated_tool_and_sends_its_result_back(self):
        agent, fake_models = self.make_agent(
            [
                function_call_response("calculate", {"expression": "6 * 7"}),
                text_response("The answer is 42."),
            ]
        )

        result = agent.run("What is 6 times 7?")

        self.assertEqual(result.final_answer, "The answer is 42.")
        self.assertEqual(result.tools_used, ["calculate"])
        self.assertEqual(len(fake_models.requests), 2)
        function_response = fake_models.requests[1]["contents"][-1].parts[0]
        self.assertEqual(
            function_response.function_response.response["result"],
            42,
        )

    def test_rejects_an_unknown_tool_without_running_it(self):
        agent, fake_models = self.make_agent(
            [function_call_response("run_code", {"code": "print(1)"})]
        )

        result = agent.run("Do something.")

        self.assertIn("unknown tool", result.final_answer)
        self.assertEqual(result.tools_used, [])
        self.assertEqual(len(fake_models.requests), 1)

    def test_rejects_invalid_tool_arguments_without_running_the_tool(self):
        agent, fake_models = self.make_agent(
            [function_call_response("calculate", {"expression": 42})]
        )

        with patch("agent.calculate") as calculate:
            result = agent.run("Calculate something.")

        self.assertIn("invalid arguments", result.final_answer)
        self.assertEqual(result.tools_used, [])
        calculate.assert_not_called()
        self.assertEqual(len(fake_models.requests), 1)

    def test_reports_api_failure_without_exposing_response_details(self):
        api_error = errors.APIError(
            code=503,
            response_json={"error": {"message": "service unavailable"}},
        )
        agent, fake_models = self.make_agent([api_error])

        result = agent.run("Find a topic.")

        self.assertIn("HTTP 503", result.final_answer)
        self.assertNotIn("service unavailable", result.final_answer)
        self.assertEqual(len(fake_models.requests), 1)

    def test_stops_after_five_gemini_requests(self):
        responses = [
            function_call_response("get_current_date", {}) for _ in range(5)
        ]
        agent, fake_models = self.make_agent(responses)

        result = agent.run("What is today's date?")

        self.assertIn("five-request", result.final_answer)
        self.assertEqual(result.tools_used, ["get_current_date"])
        self.assertEqual(len(fake_models.requests), 5)

    def test_tool_error_is_returned_to_gemini_without_crashing(self):
        agent, fake_models = self.make_agent(
            [
                function_call_response("calculate", {"expression": "1 / 0"}),
                text_response("Division by zero is not allowed."),
            ]
        )

        result = agent.run("What is one divided by zero?")

        self.assertEqual(result.final_answer, "Division by zero is not allowed.")
        tool_result = fake_models.requests[1]["contents"][-1].parts[0]
        self.assertEqual(tool_result.function_response.response["status"], "error")
        self.assertEqual(result.tools_used, ["calculate"])

    def test_rejects_a_blank_prompt(self):
        agent, fake_models = self.make_agent([text_response("Unused")])

        with self.assertRaises(ValueError):
            agent.run("  ")

        self.assertEqual(fake_models.requests, [])

    def test_requires_an_api_key_when_no_client_is_injected(self):
        project_root = Path(__file__).resolve().parent.parent
        with patch("agent.load_dotenv") as load_dotenv:
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
                with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY is missing"):
                    MiniResearchAgent()
        load_dotenv.assert_called_once_with(dotenv_path=project_root / ".env")

    def test_reads_model_name_from_environment(self):
        client = FakeClient([text_response("Ready.")])
        with patch("agent.load_dotenv"):
            with patch.dict(os.environ, {"GEMINI_MODEL": "env-model"}):
                agent = MiniResearchAgent(client=client)

        self.assertEqual(agent.model, "env-model")


if __name__ == "__main__":
    unittest.main()
