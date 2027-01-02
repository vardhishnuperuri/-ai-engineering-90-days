# Day 9: Persistent Memory AI Agent

A local-first conversational agent using the existing Google GenAI SDK, Pydantic, and SQLite. It keeps a bounded recent conversation window, saves the conversation on disk, extracts explicit user facts into long-term memory, retrieves matching facts before Gemini responds, and reports the memories supplied with each answer.

## Short-term and long-term memory

- **Short-term memory** is a configurable window of recent user and assistant messages. Day 9 stores the history locally and reloads the latest messages when the app starts again.
- **Long-term memory** is a small collection of extracted user facts, such as a preferred language, current goal, or active project. It remains when conversation history is cleared.

The agent learns from explicit statements such as `My favourite programming language is Python`, `I am learning agent design`, and `I prefer concise answers`. Duplicate facts are ignored, and a changed fact with the same key is updated. Other conversation text is not automatically promoted into a memory.

## Architecture

```text
CLI input → keyword memory retrieval + recent conversation
          → Gemini response → local history + explicit fact extraction
```

- `models.py`: strict Pydantic memory, message, and response records.
- `database.py`: SQLite schema, parameterized CRUD operations, and safe validation.
- `short_term_memory.py`: reloads and bounds recent conversation context.
- `long_term_memory.py`: extracts explicit facts, lists them, and deletes by ID.
- `memory_retrieval.py`: ranks facts using normalized keyword overlap.
- `memory_manager.py`: coordinates persistent memory operations.
- `agent.py`: constructs context and calls Gemini.
- `main.py`: interactive CLI with `/memories`, `/forget ID`, `/clear`, `/help`, and `/exit`.

## SQLite schema

`memories` contains an integer ID, a normalized unique key, the fact, and creation/update timestamps. `conversation_history` stores ordered user/model messages and timestamps. SQLite parameters are used for all values. Stored rows are validated before display or model use. The database lives at `day-09-persistent-memory-agent/data/agent_memory.sqlite3`; that directory is ignored by Git.

## Setup and environment (Windows PowerShell)

From the repository root, activate the existing environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Set `GEMINI_API_KEY` in the repository-root `.env`. The app uses the existing `GEMINI_MODEL`, defaulting to `gemini-3.5-flash-lite`. Do not paste credentials into chat or commit `.env`; credential-looking messages are rejected and not stored.

## Usage

```powershell
python .\day-09-persistent-memory-agent\main.py
```

Example:

```text
You: My favourite programming language is Python.
Assistant: I will remember that your favourite programming language is Python.
You: /exit

# Start the CLI again
You: What is my favourite programming language?
Assistant: Your favourite programming language is Python.
Memories used:
- [1] favourite programming language: Python
```

Use `/memories` to inspect saved facts, `/forget 1` to delete one by its displayed ID, and `/clear` to delete saved conversation history while keeping long-term memories. All data remains local except the prompt/context sent to Gemini for an answer.

## Tests

From the repository root, all tests use mocked Gemini responses and make no network calls:

```powershell
.\.venv\Scripts\python.exe -m pytest .\day-09-persistent-memory-agent -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m unittest discover
```

## Limitations

Fact extraction uses a small set of explicit sentence patterns and keyword overlap, so it can miss paraphrases. The recent history is stored without encryption in the local SQLite file; use the application only on a device and account where that file is appropriately protected. The agent sends retrieved facts and recent messages to Gemini when generating responses. It blocks obvious credential-bearing messages, but local storage is not an encrypted secrets vault.
