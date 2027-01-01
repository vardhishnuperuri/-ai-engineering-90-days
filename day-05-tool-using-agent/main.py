"""Run the Day 5 calculator agent in interactive or single-question mode."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from agent import CalculatorAgent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", metavar="QUESTION", help="answer one question and exit")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        print("GEMINI_API_KEY is missing. Set it in the project-root .env file.")
        return 1
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    try:
        client = genai.Client(api_key=key)
        agent = CalculatorAgent(client, model=model)
        if args.ask is not None:
            result = agent.ask(args.ask)
            print(result.answer)
            return int(bool(result.error))
        print("Ask Gemini a question. Type exit to quit.")
        while True:
            question = input("Ask> ").strip()
            if question.lower() in {"exit", "quit"}:
                return 0
            if question:
                print(agent.ask(question).answer)
    except (KeyboardInterrupt, EOFError):
        return 0
    except Exception:
        print("Unable to start Gemini. Check the SDK configuration and try again.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
