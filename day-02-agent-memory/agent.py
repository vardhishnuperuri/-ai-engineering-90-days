"""A Gemini assistant that uses saved conversation history for context."""

import os
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from memory import MemoryManager
from schemas import AgentResponse, ConversationHistory, Message

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_MODEL = "gemini-2.0-flash"


class MemoryAgent:
    """Generate context-aware answers and remember successful conversation turns.

    The Gemini client can be supplied directly for tests, so test runs do not
    require an API key or make network requests.
    """

    def __init__(
        self,
        memory_manager: Optional[MemoryManager] = None,
        model: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        """Load the project-root settings and prepare memory and Gemini."""
        load_dotenv(dotenv_path=_PROJECT_ROOT / ".env")

        self.memory_manager = (
            memory_manager if memory_manager is not None else MemoryManager()
        )
        self.client = client
        self._startup_error: Optional[str] = None

        configured_model = (
            model if model is not None else os.getenv("GEMINI_MODEL", _DEFAULT_MODEL)
        )
        if not isinstance(configured_model, str) or not configured_model.strip():
            self.model = ""
            self._startup_error = "GEMINI_MODEL must contain a model name."
        else:
            self.model = configured_model.strip()

        if self.client is None and self._startup_error is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key or not api_key.strip():
                self._startup_error = (
                    "GEMINI_API_KEY is missing from the project-root .env file."
                )
            else:
                try:
                    self.client = genai.Client(api_key=api_key.strip())
                except (OSError, ValueError):
                    self._startup_error = (
                        "Gemini could not be initialized. Check the local API "
                        "configuration."
                    )

    @staticmethod
    def _failure(answer: str, error: str) -> AgentResponse:
        """Create a schema-validated response describing a failed request."""
        return AgentResponse(answer=answer, success=False, error=error)

    def _make_request_contents(self, prompt: Message) -> List[types.Content]:
        """Convert complete recent turns to Gemini roles and append the prompt."""
        history = ConversationHistory(messages=self.memory_manager.get_context())
        contents: List[types.Content] = []

        complete_turns: List[Message] = []
        index = 0
        while index + 1 < len(history.messages):
            user_message = history.messages[index]
            assistant_message = history.messages[index + 1]
            if (
                user_message.role == "user"
                and assistant_message.role == "assistant"
            ):
                complete_turns.extend((user_message, assistant_message))
                index += 2
            else:
                index += 1

        for message in complete_turns:
            # Gemini calls assistant messages "model".
            role = "model" if message.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part(text=message.content)],
                )
            )

        # The new prompt is sent now and saved only after Gemini succeeds.
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part(text=prompt.content)],
            )
        )
        return contents

    def run(self, user_input: str) -> AgentResponse:
        """Answer one question using recent history and save a successful turn."""
        try:
            prompt = Message(role="user", content=user_input)
        except ValidationError:
            return self._failure(
                "Please enter a non-empty text question.",
                "The user input must be non-empty text.",
            )

        if self._startup_error is not None:
            return self._failure(
                "I could not start a Gemini request. Check the local configuration.",
                self._startup_error,
            )

        try:
            contents = self._make_request_contents(prompt)
        except ValidationError:
            return self._failure(
                "I could not use the saved conversation history.",
                "Stored conversation history did not match the expected schema.",
            )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
            )
        except errors.APIError as error:
            return self._failure(
                "Gemini could not complete the request. Please try again.",
                "Gemini API request failed (HTTP {0}).".format(error.code),
            )
        except (ConnectionError, TimeoutError, OSError):
            return self._failure(
                "Gemini could not be reached. Check the connection and try again.",
                "The Gemini request could not connect to the service.",
            )

        answer = getattr(response, "text", None)
        if not isinstance(answer, str) or not answer.strip():
            return self._failure(
                "Gemini returned an empty answer. Please try again.",
                "The Gemini response did not contain answer text.",
            )
        answer = answer.strip()

        try:
            self.memory_manager.add_turn(prompt.content, answer)
        except (OSError, RuntimeError, ValueError):
            return self._failure(
                "Gemini answered, but I could not save this conversation turn.",
                "Conversation memory could not be saved; existing history was "
                "not replaced.",
            )

        return AgentResponse(answer=answer, success=True)
