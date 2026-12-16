# Day 1: Mini AI Research Agent

A beginner-friendly command-line AI agent built with Python and Gemini. It can
answer questions directly or ask a model to use one of three small tools:
calculator, Wikipedia search, and the current local date.

## Project objectives

- Learn how an LLM can request tools and use their results.
- Keep tool requests explicit and validate their names and arguments before
  running them.
- Separate tools, data schemas, agent orchestration, and the terminal interface
  into understandable components.
- Keep API credentials in a local environment file rather than source code.

## Architecture

```mermaid
flowchart TD
    User[User] --> CLI[main.py<br/>Terminal input and output]
    CLI --> Agent[agent.py<br/>MiniResearchAgent]
    Agent <-->|Question, function calls, and results| Gemini[Gemini 3.5 Flash Lite<br/>google-genai SDK]
    Agent --> Validate[schemas.py<br/>Pydantic validation]
    Validate --> Dispatch[Run an approved tool]
    Dispatch --> Tools[tools.py]
    Tools --> Calculator[Safe calculator]
    Tools --> Wikipedia[Wikipedia API]
    Tools --> Date[Local date]
    Calculator --> Result[ToolResult]
    Wikipedia --> Result
    Date --> Result
    Result --> Agent
    Agent --> Final[AgentResponse]
    Final --> CLI
    CLI --> User
```

`main.py` collects questions and displays answers. `agent.py` sends the
conversation and tool descriptions to Gemini, validates any requested tool
call, runs the approved tool, and sends its result back to the model. The
Pydantic schemas in `schemas.py` keep tool inputs and outputs in a predictable
shape.

## Technologies

- **Python** for the application and its standard-library tools.
- **Google GenAI SDK (`google-genai`)** for Gemini requests and function calls.
- **Pydantic** for validating tool calls, tool results, and final responses.
- **python-dotenv** for loading configuration from the workspace-root `.env`.
- **Wikipedia public API** for article search and introductory summaries.
- **unittest** for automated, mocked tests.

Dependencies and the versions used for this project are listed in the
workspace-root [requirements.txt](../requirements.txt).

## The three tools

1. **`calculate(expression)`** safely evaluates basic arithmetic, including
   addition, subtraction, multiplication, division, modulo, and powers. It
   parses a restricted expression rather than executing arbitrary Python.
   Expression length, exponent size, and numeric result size are bounded.
2. **`search_wikipedia(query)`** searches Wikipedia and returns the first
   result's introductory summary. It needs an internet connection and reports
   network or response errors.
3. **`get_current_date()`** returns the computer's local date in `YYYY-MM-DD`
   format.

## Agent execution workflow

1. The terminal reads a question and passes it to `MiniResearchAgent`.
2. The agent sends the question and descriptions of the three allowed tools to
   the configured Gemini model.
3. If Gemini returns a function call, `ToolCall` validates that the tool name is
   allowed and that its arguments have the expected shape.
4. The agent executes only a validated tool and packages its output or error in
   a `ToolResult`.
5. The result is sent back to Gemini. The agent repeats this cycle for at most
   five Gemini requests.
6. The final answer and tool names are returned in an `AgentResponse` and shown
   in the terminal.

Invalid tool requests are rejected without running a tool. API and tool errors
are reported in the response rather than silently treated as success.

## Installation and execution

Run these commands in PowerShell from the workspace root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
if (!(Test-Path .\.env)) { Copy-Item .\.env.example .\.env }
```

Edit the workspace-root `.env` locally and replace the API-key placeholder with
your own key. Set the model to `gemini-3.5-flash-lite`, then run:

```powershell
.\.venv\Scripts\python.exe .\day-01-agent-fundamentals\main.py
```

Ask questions repeatedly. Type `exit`, `quit`, or `q` to stop. If a root `.env`
already exists, update it locally instead of replacing it with the example.

## Gemini 3.5 Flash Lite configuration

The workspace-root [.env.example](../.env.example) contains placeholders only.
It sets:

```dotenv
GEMINI_MODEL=gemini-3.5-flash-lite
```

The agent reads `GEMINI_MODEL` when it starts. The CLI uses this environment
setting, while Python callers can also select a model by passing the `model`
argument to `MiniResearchAgent`.

## Test results

### Automated tests

**16/16 automated tests passed.** They cover schema validation, tool execution,
invalid requests, API error handling, model configuration, and the five-request
limit. Gemini interactions are mocked, so these tests do not consume API quota.

Run them from the workspace root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s .\day-01-agent-fundamentals -p "test_*.py" -v
```

### Live scenarios

**5/5 scenarios passed across 6 live attempts.** The first-attempt success rate
was **80%**; the Wikipedia scenario passed on manual retry after Gemini returned
HTTP 503.

| # | Prompt / action | Outcome | Tool(s) | Status |
|---|---|---|---|---|
| 1 | “What is 245 * 36?” | 8,820 | `calculate` | Passed |
| 2 | “What is today's date?” | December 16, 2026 | `get_current_date` | Passed |
| 3 | First: “Who is Max Verstappen?” returned Gemini HTTP 503. Retried with “Search Wikipedia for Max Verstappen and give me a short summary.” | The retry generated a detailed summary covering his career, championships, and records. | `search_wikipedia` | Passed on manual retry |
| 4 | “What is today's date and what is 125 * 48?” | December 16, 2026 and 6,000 | `get_current_date`, `calculate` | Passed |
| 5 | “Hello, how are you?” | “Hello! I'm doing well, thank you for asking. How can I help you today?” | None | Passed |

## Known limitations and future improvements

- Gemini API calls need a valid key, network access, and an available model.
- Wikipedia search uses English Wikipedia and returns only the first result.
- Tool support is limited to the three listed tools; the calculator intentionally
  rejects unsupported syntax and bounds large calculations.
- A conversation can make at most five Gemini requests. There is no automatic
  retry or exponential backoff yet, so a transient HTTP 503 requires a manual
  retry.
- The agent does not keep conversation history between runs, stream answers, or
  persist research results.

Possible next steps include adding bounded exponential backoff for retryable
API failures, making the Wikipedia language configurable, adding more
validated tools, and providing optional conversation history.

## API-key security

- Keep the real key only in the workspace-root `.env`; never put it in Python
  source, documentation, screenshots, logs, or chat messages.
- `.env.example` is a template with a placeholder value, not a usable key.
- `.env` and `.venv` are ignored by Git. Keep them ignored and never force-add
  either path.
- If a key is accidentally exposed, revoke it and create a replacement.
