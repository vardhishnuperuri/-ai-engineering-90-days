# Day 5: Tool using Gemini agent

This directory adds a small Gemini agent that can answer ordinary questions or ask a tightly scoped calculator to add, subtract, multiply, or divide two numbers. It uses the repository's existing `google-genai` and `python-dotenv` dependencies and does not change Days 1–4 or the root `.env`.

## Setup and run (PowerShell)

From the repository root, activate the existing environment and install the existing requirements if needed:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Put `GEMINI_API_KEY` in the private root `.env` (the same setup used by earlier days). The model defaults to the root `GEMINI_MODEL`, or `gemini-3.5-flash-lite` if unset. Run one question:

```powershell
python .\day-05-tool-using-agent\main.py --ask "What is 148 times 37?"
python .\day-05-tool-using-agent\main.py --ask "Hello"
```

Start interactive mode:

```powershell
python .\day-05-tool-using-agent\main.py
```

Type `exit` or `quit` to leave. Live requests require a valid Gemini API key, network access, model access, and may incur API usage.

## Architecture

1. `main.py` loads the root `.env` and creates the Google GenAI client without printing the key.
2. `agent.py` sends the question and a typed `calculate` function declaration to Gemini in automatic function calling mode.
3. If Gemini returns a function call, `calculator.py` checks the exact tool name, exact argument keys, numeric types, finite values, operation, and division denominator. It uses explicit Python arithmetic operators; it never evaluates model-provided code.
4. The agent passes the structured result (or a safe tool error) back to Gemini and returns its natural-language answer.
5. The loop allows at most four model turns. Empty or malformed responses, API exceptions, and exhausted limits produce controlled messages.

## Tests

Run the offline mocked tests from the repository root:

```powershell
python -m pytest .\day-05-tool-using-agent -q
```

Tests cover the four operations, rejected values, dispatch checks, a calculator round trip, an ordinary text answer, malformed responses, API failure, missing credentials, and the turn limit. They do not make network requests.

## Deployment approach

This day is a command line learning example, so the proportionate path is to keep it local and run it from a terminal. No web framework or deployment dependency is needed. A hosted deployment would require choosing a hosting target, adding an interface and runtime configuration, and providing a Gemini key through that platform's secret store. The repository has a GitHub remote configured, but this implementation has not been pushed or deployed; access to a hosting account and its secrets is not established here.

## Limitations

- Only one operation on two numbers is supported per calculator call. There is no expression parser, so arbitrary expressions and code cannot be submitted.
- Gemini can misunderstand a question or request a wrong operation; review answers when correctness matters.
- The agent has a four-turn cap and does not retry failed API calls.
- Mocked tests verify application behavior, not current model availability or live API behavior.
- The CLI is not a multi-user service and has no authentication or persistent conversation history.
