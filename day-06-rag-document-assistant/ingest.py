"""Read, chunk, embed, and store local TXT/PDF documents."""

import hashlib
from pathlib import Path
from typing import Any

from documents import DocumentError, chunk_text, discover_documents, extract_text
from embeddings import RagError, embed_text
from vector_store import VectorStore


def ingest_paths(client: Any, store: VectorStore, paths: list[Path]) -> tuple[int, int, list[str]]:
    """Return (added-or-updated, unchanged, safe per-file error messages)."""
    files = discover_documents(paths)
    names = [path.name.casefold() for path in files]
    if len(names) != len(set(names)):
        raise DocumentError("Two selected documents have the same filename; ingest them separately.")
    updated = unchanged = 0
    errors = []
    for path in files:
        try:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            source = path.name
            if store.digest_for(source) == digest:
                unchanged += 1
                continue
            text = extract_text(path)
            chunks = chunk_text(source, text)
            embedded = [(chunk, embed_text(client, chunk.text)) for chunk in chunks]
            # Commit only after extraction and every embedding succeeded.
            store.replace_document(source, digest, embedded)
            updated += 1
        except (DocumentError, RagError, OSError) as error:
            errors.append(f"{path.name}: {error}")
    return updated, unchanged, errors
