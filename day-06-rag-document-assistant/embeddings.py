"""Small wrappers around the installed Google GenAI embedding API."""

import math
from typing import Any

from api_errors import describe_failure

EMBEDDING_MODEL = "gemini-embedding-2"


class RagError(RuntimeError):
    """A safe, user-displayable application or Gemini error."""


def embed_text(client: Any, text: str, *, query: bool = False) -> list[float]:
    """Create one finite nonzero vector using the SDK's embed_content method."""
    if not isinstance(text, str) or not text.strip():
        raise RagError("Cannot embed empty text.")
    prefix = "task: question answering | query: " if query else "title: none | text: "
    try:
        response = client.models.embed_content(model=EMBEDDING_MODEL, contents=prefix + text)
        embeddings = getattr(response, "embeddings", None) or []
        values = getattr(embeddings[0], "values", None) if embeddings else None
        if not values:
            raise RagError("Gemini returned an empty embedding.")
        vector = [float(value) for value in values]
        if not all(math.isfinite(value) for value in vector) or not any(vector):
            raise RagError("Gemini returned an invalid embedding.")
        return vector
    except RagError:
        raise
    except Exception as error:
        raise RagError(describe_failure("Embedding", error)) from None
