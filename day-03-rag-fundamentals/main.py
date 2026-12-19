"""Interactive Day 3 demonstration."""
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from agent import RagAgent
from chunker import load_chunks
from embeddings import RagError
from retriever import Retriever

HERE = Path(__file__).resolve().parent


def main() -> int:
    load_dotenv(HERE.parent / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not key or not model:
        print("Set GEMINI_API_KEY and a nonblank GEMINI_MODEL in the root .env.")
        return 1
    try:
        chunks = load_chunks(HERE / "documents")
        if not chunks:
            print("Add nonempty UTF-8 .txt files to documents/.")
            return 1
        print(f"Generation model: {model}" if model in {"gemini-3.5-flash-lite", "gemini-3.5-flash"} else "Using custom GEMINI_MODEL.")
        with genai.Client(api_key=key, http_options={
            "timeout": 60000, "retry_options": {"attempts": 1}
        }) as client:
            agent = RagAgent(client, model, Retriever(client, chunks))
            print(f"Indexed {len(chunks)} chunks. Type exit to quit.")
            while True:
                question = input("Ask> ").strip()
                if question.lower() in {"quit", "exit"}:
                    return 0
                if question:
                    try:
                        print(agent.ask(question))
                    except RagError as error:
                        print(error)
    except (EOFError, KeyboardInterrupt):
        return 0
    except RagError as error:
        print(error)
    except Exception:
        print("Check document encoding and Gemini client configuration.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
