# AI Engineering — 90 Days

## Running the Day 1–11 tests

From the repository root, run the complete pytest suite:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Pytest is configured with `--import-mode=importlib` and the eleven day directories as test paths. This avoids pytest's usual top-level module-name collisions while keeping the repository root importable for shared modules such as a future root-level `core` package. Each day's test package also activates that day's own application modules, so legacy imports such as `from agent import ...` resolve within the correct project.

Run the standard-library `unittest` discovery suite from the same directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover
```

Each day exposes its own `load_tests` hook, which delegates to an isolated loader for that day. Unittest runs the `unittest.TestCase` tests; pytest additionally runs pytest-style test functions, so the unittest total is smaller. Both commands cover Days 1–11 and require the repository's existing virtual environment and dependencies.

Install Day 11's LangGraph dependencies from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\day-11-langgraph-workflow-agent\requirements.txt
```
