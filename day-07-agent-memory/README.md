# Day 7: Persistent memory conversational agent

A local CLI for chatting with Gemini while keeping a bounded conversation in memory and a separate set of user-approved facts in SQLite. Long-term memories survive process restarts. Clearing a conversation only clears the current in-process context; `/forget` explicitly deletes saved facts.

## What agent memory means

Memory gives the application information from earlier interactions to use in a later response. This project has two distinct forms:

- **Short-term memory** is the most recent conversation turns held in RAM. It gives Gemini context during the current run and disappears when the program exits or `/clear` is used.
- **Long-term memory** is a small local SQLite table of useful facts such as a preferred language, learning goal, or active project. It can be retrieved in a later session and deleted with `/forget`.

The assistant only uses retrieved saved facts for personalization. If a personal fact was never provided, the system prompt tells Gemini to say so rather than invent it. A simple deterministic extractor saves common statements such as “My preferred programming language is Python,” “I am learning retrieval augmented generation,” and explicit “Remember that my ... is ...” statements. Use `/remember key = fact` for any other useful fact.

## Architecture

```mermaid
flowchart LR
    User[User] --> CLI[main.py]
    CLI --> Commands[Local commands]
    Commands --> Store[(SQLite memories)]
    User --> Agent[agent.py]
    Agent --> Extract[Safe fact extraction]
    Extract --> Store
    Agent --> Retrieval[memory_retrieval.py<br/>keyword overlap]
    Store --> Retrieval
    Agent --> Conversation[conversation.py<br/>recent messages in RAM]
    Agent -->|Recent turns + selected memories| Gemini[Gemini generate_content]
    Gemini --> Agent
    Agent --> CLI
```

- `conversation.py` stores at most 20 messages and limits message length. It maps assistant messages to Gemini's `model` role.
- `memory_store.py` validates and upserts up to 200 facts into SQLite. A normalized key makes updates deterministic and prevents duplicates.
- `memory_retrieval.py` ranks memories by keyword overlap. The small cap keeps this search explainable and inexpensive.
- `agent.py` extracts only a narrow set of useful personal statements plus explicit “remember that...” statements, retrieves matches, and sends them with the short-term context to Gemini.
- `main.py` hosts the interactive CLI. The SQLite file is under this folder's ignored `data` directory, not in source control.

## Install and configure (Windows PowerShell)

Run from the repository root. The project reuses the installed Gemini SDK, dotenv, and Pydantic dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in the private repository-root `.env`. `GEMINI_MODEL` is optional and defaults to `gemini-3.5-flash-lite`. Do not place secrets in conversation memories. The app also rejects memory keys or values that look like passwords, API keys, access tokens, payment credentials, or private details.

Start the agent:

```powershell
python .\day-07-agent-memory\main.py
```

The memory listing and edit commands work without a Gemini key; ordinary chat needs one.

## Example conversation and persistence across restarts

At the `You:` prompt:

```text
My preferred programming language is Python.
```

The agent saves that fact locally and can use it in its answer. Exit, then start the same command again:

```text
/exit
```

```powershell
python .\day-07-agent-memory\main.py
```

Ask:

```text
Which programming language do I prefer?
```

If Gemini is available, the agent retrieves the saved preference and prints it under `Memories used:`. This demonstrates the intended cross-session flow; automated tests also create a second `MemoryStore` instance and verify the same fact is still present. No live Gemini restart test is claimed here.

## CLI commands

| Command | Action |
| --- | --- |
| `/memories` | Show the saved long-term facts. |
| `/remember key = fact` | Add or update a fact, for example `/remember favorite editor = VS Code`. |
| `/forget keyword` | Permanently delete records whose key or fact contains the keyword. |
| `/clear` | Clear only the in-memory conversation. SQLite memories remain. |
| `/help` | Show commands. |
| `/exit` | Exit. |

The agent also automatically stores a small set of clearly stated preferences, learning goals, and project facts. Existing keys update when a new value is stated. Repeating the same value is a no-op. Sensitive or invalid facts are skipped without being saved.

## Tests

Run the offline mocked suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest .\day-07-agent-memory -q
```

Tests cover SQLite save, retrieval, update, delete, duplicate prevention, restart persistence, record validation, memory limits, sensitive-information exclusion, bounded conversation context, session clearing, Gemini request/response behavior, missing credentials, and HTTP API failures. They make no network calls.

## Limitations and privacy

- SQLite facts are readable local data and are not encrypted. Protect the file like the information it contains.
- Natural-language automatic extraction is intentionally narrow. Use `/remember` when the fact is not recognized.
- Keyword overlap can miss a relevant memory or return a weak match. There is no semantic/vector search.
- Gemini may still misunderstand context. Retrieved memories are printed so the user can inspect what informed an answer.
- Short-term history is not restored after restart. Only long-term facts persist.
- The database is a single-user local file, with a 200-record cap. No hosted deployment is included because that would need an explicit design for consent, encryption, access control, retention, and deletion.
