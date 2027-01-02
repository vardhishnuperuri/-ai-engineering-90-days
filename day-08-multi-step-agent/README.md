# Day 8: Multi-Step AI Agent

A bounded Gemini agent that turns an objective into a validated plan, chooses among four local tools, runs tasks in order, records execution state, retries tool failures at most twice, and asks Gemini to summarize the results.

## Architecture

```text
Objective → Gemini structured plan → Pydantic validation
          → sequential local tool execution → state/history
          → Gemini final response
```

- `schemas.py` defines the plan, task states, execution events, and result models.
- `agent.py` calls Gemini for planning and the final response, resolves references to earlier task results, retries failures, and enforces a ten-attempt execution limit.
- `tools.py` implements calculator, local `.txt` search, extractive text summarization, and task status lookup. Search is restricted to the local `knowledge/` directory.
- `main.py` provides interactive and one-objective CLI modes.
- `knowledge/sample_guide.txt` is synthetic sample content.

Gemini proposes task steps and tool arguments through structured JSON. Pydantic rejects unknown tools, extra fields, invalid task IDs, duplicate IDs, and references to tasks that have not run yet. Tool implementations validate their own arguments. Tool results can flow into later text arguments using a reference such as `${find_notes}`. Execution steps count attempts, including retries, so retries cannot bypass the global limit. Two retries means at most three attempts for one task.

## Why multi-step agents

Breaking an objective into smaller tasks makes the work inspectable: the app can show what it planned, which tool ran, what succeeded, and where a failure occurred. A strict tool allowlist and execution limits keep this example predictable and avoid arbitrary code execution.

## Setup (Windows PowerShell)

Run from the repository root. The project reuses the existing virtual environment and root dependencies; no package installation is needed when that environment is already set up.

```powershell
..venvScriptsActivate.ps1
```

Set `GEMINI_API_KEY` in the repository-root `.env` file. The CLI loads the existing `GEMINI_MODEL` setting, defaulting to `gemini-3.5-flash-lite`. Never paste a key into source code or commit the `.env` file.

## Run

Interactive mode:

```powershell
python .\day-08-multi-step-agent\main.py
```

Single objective:

```powershell
python .\day-08-multi-step-agent\main.py --objective "Find the Lantern Planning Day details and summarize them"
```

Example objectives:

- `Calculate 18 times 7 and explain the result.` Gemini should plan a calculator task.
- `Find the Lantern Planning Day details and summarize them.` Gemini can search `sample_guide.txt`, then pass the search result to the summarizer as `${search_task_id}`.
- `Check the status of the first step.` Gemini can choose the task status tool.

The exact plan is model-generated, so task IDs and wording can vary. Search only reads UTF-8 `.txt` files in `knowledge/`; add synthetic or otherwise authorized local text there. The calculator supports add, subtract, multiply, and divide.

## Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest .\day-08-multi-step-agent -q
.\.venv\Scripts\python.exe -m pytest -q
```

Tests mock Gemini responses and make no network calls. The root pytest configuration uses importlib mode and includes Days 1–8. Standard-library unittest discovery is also supported from the root:

```powershell
..venv\Scripts\python.exe -m unittest discover
```

## Limits

- Gemini must be available for planning and the final response; local tests do not require a key or network access.
- The tools are deliberately small: text search handles UTF-8 `.txt` files only, and summarization selects the first three sentences rather than using a second model call.
- Plans are limited by the schema to 30 tasks, execution to 10 attempts total, and tool retries to two per task.
- The agent does not perform shell commands, web browsing, file writes, or arbitrary code execution. It is an educational example, not a general autonomous system.
