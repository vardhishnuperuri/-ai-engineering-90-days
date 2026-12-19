"""Run a live chat, a single bounded question, or four offline scenarios."""
import argparse
import asyncio
import logging
from unittest.mock import AsyncMock, Mock

from google import genai
from google.genai.errors import APIError

from agent import ReliableAgent, Result
from config import Settings, load_settings
from retry import Timing


def display(result: Result) -> None:
    message = result.text or f"Could not answer ({result.error})."
    print(f"{result.model} | attempts {result.attempts} | {message}")


async def simulate() -> None:
    """Script SDK results and replace waiting with a virtual clock."""
    ok = Mock(text="Recovered")
    busy = APIError(503, {})
    limit = APIError(429, {}, response=Mock(headers={"Retry-After": "3"}))
    cases = {
        "Timeout recovery": [TimeoutError(), ok],
        "Rate-limit recovery": [limit, ok],
        "Fallback success": [busy, busy, ok],
        "Total failure": [busy, busy, busy],
    }
    for label, outcomes in cases.items():
        elapsed = 0.0

        async def advance(seconds: float) -> None:
            nonlocal elapsed
            elapsed += seconds

        timing = Timing(clock=lambda: elapsed, wall=lambda: 0, sleep=advance, jitter=lambda: 0.5)
        client = Mock()
        client.models.get = AsyncMock(return_value=Mock(supported_actions=["generateContent"]))
        client.models.generate_content = AsyncMock(side_effect=outcomes)
        result = await ReliableAgent(client, Settings(), timing).ask("Demo")
        print(f"{label} | virtual wait {elapsed:g}s", flush=True)
        display(result)


async def live(question: str | None) -> int:
    try:
        key, settings = load_settings()
    except ValueError as error:
        print(error)
        return 1
    async with genai.Client(api_key=key, http_options=settings.http_options()).aio as client:
        agent = ReliableAgent(client, settings)
        if question is not None:
            result = await agent.ask(question)
            display(result)
            return int(bool(result.error))
        print("Ask Gemini a question. Type exit to quit.")
        while True:
            prompt = input("Ask> ").strip()
            if prompt.lower() in {"exit", "quit"}:
                return 0
            if prompt:
                display(await agent.ask(prompt))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument("--ask", metavar="QUESTION")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        if args.simulate:
            asyncio.run(simulate())
            return 0
        return asyncio.run(live(args.ask))
    except (KeyboardInterrupt, EOFError):
        return 0
    except Exception:
        print("Unable to run Gemini. Check client settings and network access.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
