"""CLI for ingesting, listing, and asking questions about local documents."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from assistant import DocumentAssistant
from embeddings import RagError
from ingest import ingest_paths
from retrieval import Retriever
from vector_store import VectorStore

HERE = Path(__file__).resolve().parent
DATABASE = HERE / "data" / "document_index.sqlite3"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="index one or more TXT/PDF files or folders")
    ingest.add_argument("paths", nargs="+", type=Path)
    commands.add_parser("list", help="list documents currently indexed")
    ask = commands.add_parser("ask", help="ask a question using indexed documents")
    ask.add_argument("question")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "list":
        store = VectorStore(DATABASE)
        documents = store.documents()
        if not documents:
            print("No documents are indexed. Use the ingest command first.")
            return 0
        for source, chunks in documents:
            print(f"{source} — {chunks} chunks")
        return 0

    load_dotenv(HERE.parent / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        print("GEMINI_API_KEY is missing. Set it in the repository-root .env file.")
        return 1
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not model:
        print("GEMINI_MODEL cannot be blank.")
        return 1
    try:
        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60000, retry_options={"attempts": 1}))
        if args.command == "ingest":
            store = VectorStore(DATABASE)
            updated, unchanged, errors = ingest_paths(client, store, args.paths)
            print(f"Indexed or updated {updated} document(s); skipped {unchanged} unchanged document(s).")
            for message in errors:
                print(message)
            return int(bool(errors) and updated == 0)
        assistant = DocumentAssistant(client, model, Retriever(client, VectorStore(DATABASE)))
        print(assistant.ask(args.question))
        return 0
    except RagError as error:
        print(error)
        return 1
    except Exception:
        print("Unable to run Gemini. Check document paths, SDK configuration, and network access.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
