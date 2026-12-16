"""Beginner-friendly terminal interface for the Mini AI Research Agent.

Run this file from this folder with ``python main.py``. Install dependencies
from the workspace-root ``requirements.txt`` first, then make sure the
project-root ``.env`` has your own ``GEMINI_API_KEY`` and ``GEMINI_MODEL``.
"""

from agent import MiniResearchAgent

_EXIT_COMMANDS = {"exit", "quit", "q"}


def main() -> int:
    """Start a question-and-answer loop and return a process exit code."""
    print("Mini AI Research Agent")
    print("Ask a question, or type 'exit' to quit.")

    try:
        agent = MiniResearchAgent()
    except (OSError, RuntimeError, ValueError):
        print(
            "Could not start the agent. Check your project-root .env settings "
            "and installed dependencies."
        )
        return 1

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if question.casefold() in _EXIT_COMMANDS:
            print("Goodbye!")
            return 0
        if not question:
            print("Please enter a question, or type 'exit' to quit.")
            continue

        try:
            response = agent.run(question)
        except KeyboardInterrupt:
            print("\nThat request was cancelled. You can ask another question.")
            continue
        except (OSError, RuntimeError, ValueError):
            print(
                "Sorry, that request could not be completed. Check the "
                "connection and configuration, then try again."
            )
            continue

        print("\nAgent: {0}".format(response.final_answer))
        if response.tools_used:
            print("Tools used: {0}".format(", ".join(response.tools_used)))
        else:
            print("Tools used: none")


if __name__ == "__main__":
    raise SystemExit(main())
