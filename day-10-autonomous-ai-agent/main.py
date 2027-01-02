"""Interactive Gemini CLI for the Day 10 autonomous agent."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from agent import AutonomousAgent
from memory import MemoryError, MemoryStore

HERE = Path(__file__).resolve().parent
DATABASE_PATH = HERE / "data" / "autonomous_agent.sqlite3"
DOCUMENTS_DIR = HERE / "documents"


def _approval(key: str, fact: str) -> bool:
    print(f"\nThe agent wants to save this persistent memory:\n  {key}: {fact}")
    try:
        return input("Approve this local database write? [yes/no]: ").strip().casefold() in {"yes", "y"}
    except (EOFError, KeyboardInterrupt):
        return False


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
        memory = MemoryStore(DATABASE_PATH)
        client = genai.Client(api_key=api_key)
    except Exception:
        print("Could not initialize Gemini or local memory. Check configuration and try again.")
        return 1
    agent = AutonomousAgent(client, model, memory, DOCUMENTS_DIR, _approval)
    try:
        if args.objective is not None:
            result = agent.run(args.objective)
            print(result.answer)
            if result.error:
                print(f"Diagnostic: {result.error}")
            return int(bool(result.error))
        print("Day 10 Autonomous AI Agent. Type exit to quit.")
        while True:
            try:
                objective = input("Objective> ").strip()
            except EOFError:
                print("\nGoodbye!")
                return 0
            if objective.casefold() in {"exit", "quit"}:
                print("Goodbye!")
                return 0
            if not objective:
                print("Enter an objective or type exit.")
                continue
            result = agent.run(objective)
            print(f"\n{result.answer}")
            if result.error:
                print(f"Diagnostic: {result.error}")
            print(f"Verified complete: {'yes' if result.state.objective_complete else 'no'}")
            print(f"Tool steps: {result.state.execution_steps}; replans: {result.state.replans}")
            for task in result.state.tasks:
                print(f"- {task.task_id}: {task.status} ({task.attempts} attempt(s))")
    except KeyboardInterrupt:
        print("\nGoodbye!")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
