"""Gemini Embedding 2 uses text prefixes to distinguish questions and documents."""
import math

from google import genai
from google.genai import errors

MODEL = "gemini-embedding-2"


class RagError(Exception):
    """An error safe to display in the CLI."""


def api_error(stage: str, error: errors.APIError) -> RagError:
    """Use only status codes and local messages, never raw API payloads."""
    hints = {
        400: "Invalid request. Check the model configuration and API key.",
        401: "Check GEMINI_API_KEY.",
        403: "Check API permissions.",
        404: "Model unavailable. Check the model name.",
        429: "Rate limit or quota exceeded. Check quota or retry later.",
        503: "Service unavailable. Retry later.",
        504: "Deadline exceeded. Retry or use a faster model.",
    }
    hint = hints.get(error.code, "Gemini request failed.")
    return RagError(f"{stage} (HTTP {error.code}): {hint}")


def embed(client: genai.Client, text: str, *, query: bool = False) -> list[float]:
    """Request one vector so separate chunks never share an embedding."""
    prefix = "task: question answering | query: " if query else "title: none | text: "
    try:
        result = client.models.embed_content(model=MODEL, contents=prefix + text)
        vector = result.embeddings[0].values
        if not vector or not all(map(math.isfinite, vector)) or not any(vector):
            raise RagError("Gemini returned an invalid embedding.")
        return vector
    except errors.APIError as error:
        raise api_error("Embedding", error) from None
    except RagError:
        raise
    except Exception as error:
        raise RagError(f"Embedding failed ({type(error).__name__}).") from None
