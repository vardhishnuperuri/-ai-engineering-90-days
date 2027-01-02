"""CLI for the local-first persistent memory Gemini agent."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from agent import PersistentMemoryAgent
from database import DatabaseError, MemoryDatabase
from memory_manager import MemoryManager

HERE = Path(__file__).resolve().parent
DATABASE_PATH = HERE / "data" / "agent_memory.sqlite3"


def show_memories(memory: MemoryManager) -> None:
    records = memory.all()
    if not records:
        print("No long-term memories saved.")
        return
    print("Long-term memories:")
    for record in records:
        print(f"[{record.id}] {record.key.replace('_', ' ')}: {record.fact}")


def main() -> int:
    load_dotenv(HERE.parent / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not model:
        print("GEMINI_MODEL cannot be blank.")
        return 1
    try:
        database = MemoryDatabase(DATABASE_PATH)
        client = genai.Client(api_key=api_key) if api_key else None
        agent = PersistentMemoryAgent(client, model, database)
    except (DatabaseError, ValueError, OSError):
        print("Could not initialize local memory or Gemini settings.")
        return 1
    manager = agent.memory
    print("Day 9 Persistent Memory Agent. Type /help for commands.")
    try:
        while True:
            try:
                user_text = input("\nYou: ").strip()
            except EOFError:
                print("\nGoodbye!")
                return 0
            command = user_text.casefold()
            if command == "/exit":
                print("Goodbye!")
                return 0
            if command == "/help":
                print("/memories  List saved facts\n/forget ID  Delete one memory\n/clear  Clear saved conversation history\n/exit  Quit")
                continue
            if command == "/memories":
                try:
                    show_memories(manager)
                except DatabaseError as error:
                    print(error)
                continue
            if command.startswith("/forget"):
                parts = user_text.split(maxsplit=1)
                if len(parts) != 2 or not parts[1].isdigit():
                    print("Use /forget ID, where ID is shown by /memories.")
                    continue
                try:
                    print("Memory deleted." if manager.delete(int(parts[1])) else "No memory with that ID was found.")
                except DatabaseError as error:
                    print(error)
                continue
            if command == "/clear":
                try:
                    count = agent.short_term.clear()
                    print(f"Cleared {count} saved conversation message(s). Long-term memories are kept.")
                except DatabaseError as error:
                    print(error)
                continue
            if user_text.startswith("/"):
                print("Unknown command. Type /help for available commands.")
                continue
            result = agent.ask(user_text)
            print(f"\nAssistant: {result.answer}")
            if result.memories:
                print("Memories used:")
                for item in result.memories:
                    print(f"- [{item.id}] {item.key.replace('_', ' ')}: {item.fact}")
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
