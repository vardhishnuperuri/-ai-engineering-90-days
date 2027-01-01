"""Safe text extraction and overlapping word based chunking for local files."""

from dataclasses import dataclass
from pathlib import Path


class DocumentError(ValueError):
    """A document is unsupported, unreadable, malformed, or empty."""


@dataclass(frozen=True)
class TextChunk:
    source: str
    number: int
    text: str


def extract_text(path: Path) -> str:
    """Read UTF-8 TXT or extract text from PDF without executing its contents."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise DocumentError("Choose a regular local file.")
    suffix = path.suffix.casefold()
    try:
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8-sig")
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                raise DocumentError("PDF support requires pypdf. Install the Day 6 requirements.") from None
            reader = PdfReader(str(path), strict=False)
            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")
            text = "\n".join(pages)
        else:
            raise DocumentError("Only .txt and .pdf documents are supported.")
    except DocumentError:
        raise
    except Exception as error:
        raise DocumentError(f"Could not read {path.name} ({type(error).__name__}).") from None
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not text.strip():
        raise DocumentError(f"{path.name} contains no extractable text.")
    return text


def chunk_text(source: str, text: str, size: int = 120, overlap: int = 24) -> list[TextChunk]:
    """Split text into numbered overlapping word windows."""
    if type(size) is not int or type(overlap) is not int or size <= 0 or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size.")
    words = text.split()
    stride = size - overlap
    result = []
    for number, start in enumerate(range(0, len(words), stride), start=1):
        result.append(TextChunk(source, number, " ".join(words[start:start + size])))
        if start + size >= len(words):
            break
    return result


def discover_documents(paths: list[Path]) -> list[Path]:
    """Expand file and directory inputs to sorted, supported regular files."""
    found: set[Path] = set()
    for item in paths:
        path = Path(item)
        if path.is_symlink():
            continue
        if path.is_file():
            found.add(path.resolve())
        elif path.is_dir():
            found.update(p.resolve() for p in path.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.casefold() in {".txt", ".pdf"})
        else:
            raise DocumentError(f"Path does not exist: {path}")
    return sorted(found, key=lambda p: str(p).casefold())
