# Day 11: LangGraph Stateful Workflow Agent

This project uses a real LangGraph `StateGraph` to plan and execute a small local workflow. LangGraph controls node transitions, persists graph state through its SQLite checkpointer, and pauses at an interrupt for human approval before sensitive memory writes.

## Graph architecture

```text
START → plan → execute ──more steps──→ execute
                  │                       │
                  ├─ memory save pending → approval ──approved──→ execute
                  │                                  └─rejected──→ finalize
                  ├─ failure, retry budget left → execute
                  ├─ failure, retries exhausted → plan (bounded replan)
                  └─ plan exhausted → evaluate ──incomplete, budget left──→ plan
                                            └─ complete/limit/error → finalize → END
```

These are conditional LangGraph edges. They inspect validated state and choose the next graph node. A tool execution, retry, approval decision, evaluation, and replan are separate graph transitions, so LangGraph checkpoints the state between them.

- `state.py` defines Pydantic plan, event, decision, and workflow models plus graph-state transition validation.
- `nodes.py` implements the five named nodes: `plan`, `execute`, `evaluate`, `approval`, and `finalize`.
- `graph.py` builds the `StateGraph` and owns conditional route functions.
- `tools.py` provides calculator, local text search, summarization, Day 9 read-only memory lookup, and approved local memory save.
- `checkpointer.py` manages LangGraph's SQLite `SqliteSaver` and summarizes saved threads.
- `main.py` starts and inspects durable workflows and resumes approval interrupts.

## State, limits, and recovery

The Pydantic workflow state contains the workflow/thread ID, objective, current plan and step, completed step IDs, execution history, retries, approval status, pending action, result, error, and counters. Nodes validate the merged state before returning updates. Completed step IDs survive replanning, and a resumed graph starts at LangGraph's saved next node; it does not replay completed nodes.

Execution is capped at ten tool attempts. Tool failures get one initial attempt and at most two retries. Invalid generated tool arguments are recorded with redacted field-level diagnostics and trigger replanning immediately, without wasting tool attempts. Replanning is limited to two rounds, so repeated malformed plans terminate. An incomplete evaluator result can also request a bounded replan. Model errors record their stage and provider status without exposing raw payloads.

The `memory_save` tool is always treated as sensitive. The `execute` node does not call it while approval is missing. The `approval` node invokes LangGraph `interrupt()` with the proposed tool and arguments. Only a strict boolean approval supplied through `Command(resume=...)` can resume that action. A rejection or malformed/missing response ends without executing the action.

## Local tools and memory

- **Calculator:** four basic arithmetic operations with strict input validation.
- **Document search:** reads UTF-8 `.txt` files only from this project's `documents/` folder.
- **Summarizer:** short extractive summary using the first three sentences.
- **Memory search:** reads Day 9's SQLite `memories` table through a read-only adapter when that database exists.
- **Memory save:** stores a validated fact in Day 11's separate SQLite file after approval.

Each tool has one strict Pydantic argument model in `tools.py`. The planner prompt receives descriptions, generated JSON schemas, and examples from those same models that validate arguments at dispatch. Unknown fields and invalid types are rejected. `document_search` requires a query; filename is optional, and search returns lines matching any query term. `summarize.text` can reference an earlier step as `${step_id}` to consume that step's saved result.

The Day 11 checkpoint database is `data/workflow_checkpoints.sqlite3`; approved Day 11 memories use `data/workflow_memories.sqlite3`. Both are ignored by Git. Checkpoints and memories are local and unencrypted, so protect the local account and disk. The graph sends the objective, plan context, and execution results to Gemini for planning/evaluation/finalization.

## Setup (Windows PowerShell)

Run from the repository root. Install Day 11's isolated dependencies into the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\day-11-langgraph-workflow-agent\requirements.txt
```

Set `GEMINI_API_KEY` and, optionally, `GEMINI_MODEL` in the repository-root `.env`. The default model is `gemini-3.5-flash-lite`. `.env.example` documents those names; never commit a real key or print `.env` contents.

## CLI workflow

Start a workflow. It receives a unique UUID used as LangGraph's checkpoint `thread_id`:

```powershell
python .\day-11-langgraph-workflow-agent\main.py start "Find the Lantern Day date and summarize the workshop guide"
```

Inspect a workflow and list saved workflows:

```powershell
python .\day-11-langgraph-workflow-agent\main.py status WORKFLOW_ID
python .\day-11-langgraph-workflow-agent\main.py list
```

When `start` pauses at a memory-save interrupt, it prints the workflow ID, proposed action, and arguments. After inspecting those arguments, resume from the same or a later process with an explicit decision:

```powershell
python .\day-11-langgraph-workflow-agent\main.py resume WORKFLOW_ID --approve
python .\day-11-langgraph-workflow-agent\main.py resume WORKFLOW_ID --reject
```

`resume` requires one of those flags. It passes a `Command(resume=...)` to the interrupted graph and reuses the same checkpoint thread. A missing approval is never interpreted as approval.

## Tests and manual smoke test

All automated tests mock Gemini and use deterministic local tools. They include full-graph integration, SQLite saver restart, approval/rejection, replan/retry routes, and proof that a step completed before an approval pause is not executed twice.

```powershell
..venv\Scripts\python.exe -m pytest .\day-11-langgraph-workflow-agent\tests -q
..venv\Scripts\python.exe -m pytest -q
..venv\Scripts\python.exe -m unittest discover
```

For a manual Gemini smoke test, configure the root `.env`, then run:

```powershell
python .\day-11-langgraph-workflow-agent\main.py start "Find the Lantern Day date and summarize the workshop guide"
```

Use the returned workflow ID with `status`. To exercise human-in-the-loop, start `"Remember that my active project is the Cedar Bay Workshop"`; review the displayed pending memory, then use `resume WORKFLOW_ID --approve` or `--reject`. No live API calls are made by pytest.

## Design limitations

The planner and evaluator depend on Gemini and may return invalid or incomplete work; Pydantic validation and stage-specific errors make those failures visible. Keyword memory matching is intentionally lightweight. The SQLite checkpointer is suited to this local learning project, not a concurrent production service. Document search is limited to local plain text, and the summarizer is extractive.
