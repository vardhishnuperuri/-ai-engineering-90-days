# Day 2: Memory-enabled AI Assistant

## Project overview and objectives

This project extends the Day 1 agent with conversation memory. It is a small,
beginner-friendly example of how an AI assistant can use earlier messages to
answer follow-up questions and retain its conversation when the program is
restarted.

The objectives are to:

- Keep a complete local record of user and assistant messages.
- Give Gemini a bounded amount of recent conversation context.
- Restore the conversation from disk on the next launch.
- Validate messages and agent responses with Pydantic.
- Save each successful user/assistant turn as one atomic operation.
- Provide a terminal interface for asking questions and managing memory.

## AI agent memory fundamentals

An LLM does not automatically remember earlier requests between independent
calls. An application can provide relevant conversation messages with each
request and store messages outside the model so they can be loaded later.

This project separates memory into two ideas:

- **Short-term memory:** the in-process list of messages used while the
  application is running. The agent selects recent messages from this list to
  build a Gemini request.
- **Persistent memory:** the complete history saved locally in
  `day-02-agent-memory\memory.json`. A new `MemoryManager` loads that file when
  the application starts.

The full stored history is not removed when the context window advances. The
window limits what is sent to Gemini, not what is retained on disk.

### Sliding-window context management

The default window contains the **10 most recent messages**. This limit is
message-based, not token-based: a short message and a very long message each
count as one. The agent uses complete user/assistant turns from that recent
window where possible, maps stored `assistant` messages to Gemini's `model`
role, and adds the current user prompt once.

Older stored messages are **not automatically searched or retrieved by
relevance**. They remain in the JSON history, but are not added to a request
unless they are in the active recent window. This version does not summarize
or perform semantic search over older history.

## Architecture

```mermaid
flowchart LR
    User[User] --> CLI[Terminal interface<br/>main.py]
    CLI --> Agent[MemoryAgent<br/>agent.py]
    CLI --> Manager[MemoryManager<br/>memory.py]
    Agent -->|Recent context| Manager
    Manager <--> JSON[(Local JSON history)]
    Agent --> Schemas[Pydantic validation<br/>schemas.py]
    Agent -->|Context plus current prompt| Gemini[Google Gemini API]
    Gemini -->|Generated answer| Agent
    Agent -->|After successful response| Manager
    Manager -->|Atomic JSON replacement| JSON
    Agent --> CLI
    CLI --> User
```

## Agent execution workflow

1. `main.py` creates a `MemoryManager`, which loads and validates the saved JSON
   history, then creates a `MemoryAgent`.
2. The CLI accepts a question or handles a local slash command. Slash commands
   are not sent to Gemini.
3. For a question, `MemoryAgent` validates the input and obtains the recent
   context window.
4. The context is validated with the Pydantic schemas. Stored assistant roles
   are converted to Gemini's `model` role, and the current prompt is appended
   once.
5. The agent sends the request to Gemini. API failures and empty responses are
   returned as validated failure responses; no incomplete turn is saved.
6. After a successful non-empty answer, `MemoryManager.add_turn()` validates
   and saves the user message and assistant answer together.
7. The CLI displays the answer. The next request can use the updated context.

## Project directory structure

```text
ai-engineering-90-days\
|-- .env                         # Local Gemini settings; ignored by Git
|-- .env.example                 # Safe template; no real credentials
|-- .venv\                       # Python virtual environment; ignored by Git
|-- requirements.txt
|-- day-02-agent-memory\
    |-- agent.py
    |-- main.py
    |-- memory.py
    |-- schemas.py
    |-- test_agent.py
    |-- test_main.py
    |-- test_memory.py
    |-- test_schemas.py
    |-- memory.json              # Created at runtime; ignored by Git
    |-- memory-tmp-*.json        # Atomic-write temporary files; ignored by Git
    |-- README.md
```

The JSON files shown are runtime files and do not need to exist in a fresh
checkout.

## Technologies used

- **Python** for the application and terminal interface.
- **Google GenAI SDK (`google-genai`)** for Gemini requests.
- **python-dotenv** for loading local settings from the project-root `.env`.
- **Pydantic** for validating messages, conversation history, and agent
  responses.
- **pytest** and mocks for automated, quota-free tests.
- **JSON** for local persistent conversation storage.

## Installation and execution

Run these commands from the project root in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit the local `.env` file and set `GEMINI_API_KEY` to your own key. Do not
paste credentials into source code, documentation, terminal output, or
commits. The agent reads `GEMINI_MODEL` when configured; otherwise its default
is `gemini-2.0-flash`.

Start the application from the project root:

```powershell
python day-02-agent-memory\main.py
```

Run the Day 2 tests without making Gemini requests:

```powershell
python -m pytest day-02-agent-memory -q
```

Run the Day 1 regression tests separately:

```powershell
python -m pytest day-01-agent-fundamentals -q
```

## Terminal commands

| Command | Action |
| --- | --- |
| `/help` | Show available commands. |
| `/history` | Display the full locally stored conversation history. |
| `/context` | Display messages in the active sliding window. |
| `/clear` | Ask for confirmation before deleting saved memory. Enter `yes` or `y` to confirm. |
| `/exit` | Close the application gracefully. |

Empty input produces a reminder. Unknown slash commands remain local and are
not sent to Gemini. Other text is treated as a question.

## Atomic JSON persistence and corruption protection

Each successful turn is validated and persisted as a pair. The memory manager
writes the candidate history to a temporary JSON file in the same directory,
flushes it, then uses `os.replace()` to replace the saved file. The in-memory
history is updated only after the replacement succeeds. If the disk write
fails, the previous in-memory and saved histories remain intact.

When loading JSON, the manager validates its structure and message roles. If
the file is malformed or contains invalid data, it warns and leaves the file
unchanged instead of silently overwriting it. Further saves are refused until
the user explicitly clears the damaged history.

The CLI asks for confirmation before calling `clear()`. Clearing removes the
saved JSON file and empties the in-memory history.

## Security and privacy considerations

- The Gemini API key belongs in the root `.env` file, which is excluded from
  Git. Never commit or share it.
- `.venv` is excluded from Git.
- `day-02-agent-memory\memory.json` and matching JSON files in that folder,
  including `memory-tmp-*.json`, are excluded from Git by the root ignore
  rules.
- Conversation history is stored locally as readable plaintext JSON. Anyone
  with access to the computer and file can read it; this project does not
  encrypt the history.
- Do not save sensitive personal, financial, or confidential information in
  the conversation.
- Automated tests use temporary directories and mocked Gemini clients. They do
  not require a real API key or make live API requests.

## Testing results

The permanent automated tests cover memory storage and restoration, sliding
windows, atomic writes and simulated disk failures, corrupted JSON handling,
clearing, schema validation, Gemini role conversion and prompt de-duplication,
API and empty-response errors, missing API keys, and CLI command behavior.

- **Day 2:** 27 passed.
- **Day 1 regression:** 16 passed.

## Live testing results

Manual live testing reported:

- **18 messages** stored in persistent history.
- **10 messages** in the active context window.
- Conversation history restored successfully after restarting the application.
- A follow-up question correctly recalled **Max Verstappen** from the earlier
  conversation.

These are reported test outcomes; no saved conversation file or its contents
are included in this documentation.

## Key learning outcomes

- LLM calls are stateless unless an application supplies prior context.
- In-memory context and persistent storage solve different problems.
- A sliding window bounds the number of messages sent, while preserving the
  complete stored history.
- Message-count limits are not token limits.
- Validating data at boundaries helps detect malformed inputs and stored files.
- Writing a temporary file and atomically replacing the destination protects
  the previous history from partial writes.
- Mocked tests can check agent and CLI behavior without spending API quota.

## Current limitations and future improvements

Current limitations:

- The context window is message-based and does not estimate or cap tokens.
- Only recent messages are used. Older messages are not retrieved by relevance.
- Persistent data is a local, unencrypted JSON file.
- The JSON implementation is intended for a single local user; it does not
  coordinate simultaneous writers across processes.
- There is no conversation search, summarization, or memory-management UI
  beyond viewing and clearing history.

Possible future improvements:

- Add token-aware context sizing and safe truncation.
- Add searchable or semantic retrieval for older conversation messages.
- Summarize older turns while preserving important facts.
- Add optional encryption, multiple conversation profiles, and retention
  controls.
- Add concurrency protection and more detailed persistence diagnostics.
