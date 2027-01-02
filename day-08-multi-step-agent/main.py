"""Interactive and single-objective CLI for the Day 8 multi-step agent."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from agent import MultiStepAgent

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", help="run one objective and exit")
    args = parser.parse_args()
    load_dotenv(HERE.parent / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not api_key:
        print("GEMINI_API_KEY is missing. Set it in the repository-root .env file.")
        return 1
    if not model:
        print("GEMINI_MODEL cannot be blank.")
        return 1
    try:
        client = genai.Client(api_key=api_key)
    except Exception:
        print("Unable to initialize Gemini. Check the SDK configuration and try again.")
        return 1
    agent = MultiStepAgent(client, model, HERE / "knowledge")
    try:
        if args.objective is not None:
            result = agent.run(args.objective)
            print(result.answer)
            return int(bool(result.error))
        print("Day 8 Multi-Step Agent. Enter an objective or type exit.")
        while True:
            objective = input("Objective> ").strip()
            if objective.casefold() in {"exit", "quit"}:
                return 0
            result = agent.run(objective)
            print(f"\n{result.answer}")
            print(f"Execution steps: {result.state.execution_steps}")
            for task in result.state.tasks:
                print(f"- {task.task_id}: {task.status} ({task.attempts} attempt(s))")
    except (KeyboardInterrupt, EOFError):
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
