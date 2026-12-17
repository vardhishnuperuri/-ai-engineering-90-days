"""Interactive terminal interface for the Day 2 memory-enabled assistant."""

from typing import List

from agent import MemoryAgent
from memory import MemoryManager, Message
from schemas import AgentResponse


def _show_messages(title: str, messages: List[Message]) -> None:
    """Print a numbered list of stored messages, or explain when it is empty."""
    print(title)
    if not messages:
        print("  No messages to display.")
        return

    for number, message in enumerate(messages, start=1):
        print(
            "  {0}. {1}: {2}".format(
                number,
                message["role"].capitalize(),
                message["content"],
            )
        )


def _show_help() -> None:
    """Explain the local commands the user can enter in the terminal."""
    print("Commands:")
    print("  /history  Show all saved messages")
    print("  /context  Show messages in the active sliding window")
    print("  /clear    Clear saved memory after confirmation")
    print("  /help     Show this help")
    print("  /exit     Close the assistant")
    print("Enter any other text to ask Gemini a question.")


def main() -> int:
    """Start the interactive loop and return a process exit code."""
    print("Day 2 Memory-enabled AI Assistant")

    try:
        memory = MemoryManager()
        restored_count = len(memory.get_messages())
        agent = MemoryAgent(memory_manager=memory)
    except KeyboardInterrupt:
        print("\nStartup cancelled. Goodbye!")
        return 0
    except (OSError, RuntimeError, ValueError):
        print("Could not initialize saved memory or the assistant configuration.")
        return 1

    print("Restored {0} message(s) from saved conversation history.".format(restored_count))
    print("Type /help to see commands.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            return 0
        except EOFError:
            print("\nEnd of input. Goodbye!")
            return 0

        if not user_input:
            print("Please enter a question or a command.")
            continue

        command = user_input.casefold()
        if command == "/exit":
            print("Goodbye!")
            return 0
        if command == "/help":
            _show_help()
            continue
        if command == "/history":
            _show_messages("Full saved history:", memory.get_messages())
            continue
        if command == "/context":
            _show_messages("Active sliding-window context:", memory.get_context())
            continue
        if command == "/clear":
            try:
                confirmation = input("Clear all saved messages? Type yes to confirm: ")
            except KeyboardInterrupt:
                print("\nClear cancelled.")
                continue
            except EOFError:
                print("\nEnd of input. Goodbye!")
                return 0

            if confirmation.strip().casefold() not in ("yes", "y"):
                print("Clear cancelled; saved history was kept.")
                continue
            try:
                memory.clear()
            except OSError:
                print("Could not clear saved history. No further changes were made.")
                continue
            print("Saved conversation history cleared.")
            continue

        if user_input.startswith("/"):
            # Slash commands stay local, including unknown commands.
            print("Unknown command. Type /help to see available commands.")
            continue

        try:
            response: AgentResponse = agent.run(user_input)
        except KeyboardInterrupt:
            print("\nRequest cancelled. You can ask another question.")
            continue
        except (OSError, RuntimeError, ValueError):
            print("Sorry, the assistant could not complete that request.")
            continue

        if response.success:
            print("\nAssistant: {0}".format(response.answer))
        else:
            print(
                "\nSorry, I couldn't complete that request: {0}".format(
                    response.error or "Please try again."
                )
            )


if __name__ == "__main__":
    raise SystemExit(main())
