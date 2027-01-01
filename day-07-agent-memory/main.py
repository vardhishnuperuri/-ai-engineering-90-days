"""Interactive Gemini agent with bounded session history and durable user memories."""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from agent import MemoryAgent
from conversation import Conversation
from memory_store import MemoryStore, MemoryStoreError

HERE = Path(__file__).resolve().parent
DATABASE = HERE / "data" / "memories.sqlite3"


def _show_memories(store: MemoryStore) -> None:
    memories = store.all()
    if not memories:
        print("No persistent memories saved.")
        return
    print("Persistent memories:")
    for item in memories:
        print(f"- {item.key.replace('_', ' ')}: {item.fact}")


def _remember(store: MemoryStore, command: str) -> None:
    body = command[len("/remember"):].strip()
    key, separator, fact = body.partition("=")
    if not separator:
        print("Use /remember key = fact")
        return
    try:
        action = store.remember(key, fact)
        print({"added": "Memory saved.", "updated": "Memory updated.", "unchanged": "That memory is already saved."}[action])
    except MemoryStoreError as error:
        print(error)


def main() -> int:
    load_dotenv(HERE.parent / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not model:
        print("GEMINI_MODEL cannot be blank.")
        return 1
    try:
        store = MemoryStore(DATABASE)
        client = genai.Client(api_key=api_key) if api_key else None
        agent = MemoryAgent(client, model, Conversation(), store)
    except (MemoryStoreError, ValueError, OSError):
        print("Could not initialize local memory or Gemini settings.")
        return 1

    print("Day 7 Persistent Memory Agent. Type /help for commands.")
    try:
        while True:
            try:
                user_text = input("\nYou: ").strip()
            except EOFError:
                print("\nGoodbye!")
                return 0
            if not user_text:
                print("Enter a message or command.")
                continue
            command = user_text.casefold()
            if command == "/exit":
                print("Goodbye!")
                return 0
            if command == "/help":
                print("/memories  List persistent facts\n/remember key = fact  Save or update a fact\n/forget keyword  Delete matching facts\n/clear  Clear this conversation only\n/exit  Quit")
                continue
            if command == "/memories":
                try:
                    _show_memories(store)
                except MemoryStoreError as error:
                    print(error)
                continue
            if command == "/remember" or command.startswith("/remember "):
                _remember(store, user_text)
                continue
            if command == "/forget" or command.startswith("/forget "):
                keyword = user_text[len("/forget"):].strip()
                try:
                    count = store.forget(keyword)
                    print(f"Deleted {count} matching memory record(s).")
                except MemoryStoreError as error:
                    print(error)
                continue
            if command == "/clear":
                agent.conversation.clear()
                print("Current conversation cleared. Persistent memories are kept.")
                continue
            if user_text.startswith("/"):
                print("Unknown command. Type /help for available commands.")
                continue

            result = agent.ask(user_text)
            print(f"\nAssistant: {result.answer}")
            if result.memories:
                print("Memories used:")
                for item in result.memories:
                    print(f"- {item.key.replace('_', ' ')}: {item.fact}")
            else:
                print("Memories used: none")
    except KeyboardInterrupt:
        print("\nGoodbye!")
        return 0
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
