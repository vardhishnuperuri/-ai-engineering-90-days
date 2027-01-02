# Day 10: Autonomous AI Agent

Day 10 is a bounded Gemini agent that interprets an objective, retrieves relevant local memories, builds a structured tool plan, executes tasks one at a time, observes results, retries failures, replans when needed, verifies completion, and reports the outcome. It uses the repository's existing Google GenAI SDK and Pydantic installation.

## Architecture

```text
Objective
   ↓
Memory retrieval → Gemini structured plan → Pydantic validation
   ↓
Next task → allowlisted tool → observed result and execution state
   ↓ failure                         ↓ all planned steps
Retry (at most 2) → replan (at most 2) → Gemini completion evaluation
                                             ↓
                                  Gemini final response
                                             ↓
                               local SQLite run history
```

- `agent.py` runs the bounded objective loop and coordinates planning, execution, state, replanning, and final reporting.
- `planner.py` asks Gemini for structured plans and recovery plans. `Evaluator` checks whether completed results support the objective and generates the final answer.
- `executor.py` substitutes earlier results such as `${search}` into later text arguments and dispatches one task.
- `tools.py` implements the explicit tool allowlist.
- `memory.py` provides local SQLite memory search/save and execution history.
- `state.py` manages task records and observable events.
- `models.py` validates plans, task state, evaluation, tool result, and agent result with Pydantic.
- `main.py` provides interactive and one-objective CLI modes.

## Planning and execution lifecycle

Gemini receives the objective and relevant memory snippets and returns JSON validated against the Pydantic `ExecutionPlan`. To keep Gemini's schema complexity bounded, the provider-facing schema represents tool arguments as a JSON object string; Day 10 parses that string and performs full local Pydantic and tool-specific validation. Task IDs can be readable strings and are checked for uniqueness locally. Plans can contain up to 30 tasks, but the agent executes at most 10 tool attempts total. An attempt includes a retry. Each task gets an initial attempt plus no more than two retries. A task that still fails causes Gemini to generate a recovery plan; completion-evaluation failures or incomplete results can also trigger replanning. Replanning is limited to two rounds. Repeated task IDs retain their attempt count, preventing a replan from resetting the retry budget.

After every tool call, the agent stores success/failure and its result in `AgentState`. A structured Gemini evaluator then reports whether the objective is supported by the observed successful results. If the objective remains incomplete, the final response says so. The agent never executes model-provided Python, shell commands, or tools outside the allowlist.

## Tools and memory integration

- **Calculator:** add, subtract, multiply, and divide with validated numeric arguments.
- **Local document search:** searches UTF-8 `.txt` files under `documents/` only. A synthetic sample guide is included.
- **Text summarizer:** creates a short extractive summary from the first three sentences.
- **Persistent memory search:** retrieves matching local SQLite facts using normalized keyword overlap.
- **Memory save:** stores or updates one local fact only after the CLI user explicitly approves the proposed key and fact. A denial ends that save request without replanning it.
- **Task status checker:** reports current task states from the execution record.

The database is separate from Day 9 at `day-10-autonomous-ai-agent/data/autonomous_agent.sqlite3`. It stores approved memories and local execution history. SQL values use parameters. Sensitive-looking memory values are rejected, and execution-history fields are redacted if they look credential-related. Local SQLite history is not encrypted.

## Setup (Windows PowerShell)

From the repository root, activate the existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Set `GEMINI_API_KEY` in the repository-root `.env`. `GEMINI_MODEL` is optional and defaults to `gemini-3.5-flash-lite`. The app reads environment settings without printing their values. Do not commit `.env` or place credentials in an objective.

## Run

Interactive CLI:

```powershell
python .\day-10-autonomous-ai-agent\main.py
```

Run one objective and exit:

```powershell
python .\day-10-autonomous-ai-agent\main.py --objective "Find the Lantern Festival date and summarize the workshop guide"
```

For a memory-save task, the CLI displays the proposed key and fact and asks for `yes` or `no` before writing to SQLite. Objectives that only calculate, search, summarize, or inspect task status have no approval prompt because those tools do not make persistent changes.

Example objectives:

- `Calculate 17 times 8 and explain the result.`
- `Find the Lantern Festival date in the local guide and summarize it.`
- `Search my saved memories for my active project.`
- `Remember that my active project is the Cedar Bay Workshop assistant.` (The memory write requires approval.)

## Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest .\day-10-autonomous-ai-agent -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m unittest discover
```

Day 10 tests mock Gemini planning, evaluation, and final responses, so they make no network calls and need no API key.

## Limitations

Planning and completion evaluation depend on Gemini and can be wrong. Tool inputs are validated and execution is bounded, but the system is an educational example, not a general-purpose autonomous operator. Document search only supports plain text in the project documents directory. Memory retrieval uses simple keyword overlap. The SQLite file is local and unencrypted; protect access to the local account and disk.
