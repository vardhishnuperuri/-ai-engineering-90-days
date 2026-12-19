# Day 4 • Agent reliability

A small Gemini CLI that bounds the time and number of requests spent on one answer. Use Python 3.11+ for asyncio.timeout and the existing root requirements. No extra installation is needed in the project virtual environment.

## Run from the repository root in PowerShell

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s day-04-agent-reliability -p test_reliability.py -v
.\.venv\Scripts\python.exe .\day-04-agent-reliability\main.py --simulate
```

Both commands work without credentials. The simulation scripts SDK outcomes and advances a virtual clock instead of sleeping. Windows needs local socket pairs to start asyncio, even offline.

| Scenario | Attempts | Virtual wait | Outcome |
| --- | ---: | ---: | --- |
| Timeout | 2 | 0.75 s | Primary recovers |
| HTTP 429 | 2 | 3 s | Primary honors Retry-After |
| Two HTTP 503s | 3 | 2.25 s | Verified fallback answers |
| Three HTTP 503s | 3 | 2.25 s | Controlled failure |

## Live demo

The CLI reads GEMINI_API_KEY and GEMINI_MODEL from the existing root .env. Shell variables take priority. Clear an old shell override to use the shared model. Live prompts go to Gemini and may incur charges.

```powershell
$env:GEMINI_MODEL = $null
.\.venv\Scripts\python.exe .\day-04-agent-reliability\main.py --ask "In one sentence, why use jitter when retrying requests?"
.\.venv\Scripts\python.exe .\day-04-agent-reliability\main.py
```

Type exit or quit to stop. Each question is independent. Single-question mode exits with code 1 on failure. In interactive mode you can ask another question after a failure.

The primary defaults to gemini-3.5-flash-lite. The fallback defaults to gemini-3.1-flash-lite. To change it for the current session, set a distinct Gemini model ID before starting the CLI, or use off to disable fallback.

```powershell
$env:DAY04_FALLBACK = "off"
.\.venv\Scripts\python.exe .\day-04-agent-reliability\main.py --ask "Explain exponential backoff."
$env:DAY04_FALLBACK = $null
```

## Follow one request

1. **config.py** sets the SDK to one attempt. The SDK deadline is 15 seconds. Use Settings to change timeout, budget or attempt count.
2. **agent.py** starts a 40-second monotonic budget per question. At most three attempts run, each limited to 15 seconds or the remaining budget. The last attempt after transient failures checks fallback metadata for generateContent before sending the prompt. That extra metadata request shares the final attempt's time limit. Failed verification stops generation. With fallback disabled all attempts use the primary.
3. **errors.py** retries only timeouts and HTTP 429, 500, 502, 503 and 504. It recognizes the installed SDK transport's httpx2 timeout exceptions. Invalid requests, credential errors, empty responses and unknown exceptions stop immediately. JSON warnings on stderr contain attempt number, stage, safe reason and planned wait. A null wait means no retry. Raw exceptions, prompts and credentials stay out of these logs.
4. **retry.py** chooses a random delay in the upper half of a window that doubles from one second up to eight. A Retry-After delay in seconds or an HTTP date is a minimum, even above eight seconds. If the delay would consume the budget, the agent stops without sleeping.
5. **main.py** displays the result or a safe failure message. **test_reliability.py** uses mocked clients, virtual time and immediate cancellation.

## Limits

The budget covers each ask call, including backoff and verification. It excludes client startup, terminal input and shutdown. Async cancellation stops local waiting but cannot guarantee that Gemini stops processing a submitted request. Retrying may incur duplicate charges. Model metadata cannot guarantee available quota or permission to generate. The agent does not persist rate limits between questions.
