"""Load local text into overlapping word windows."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str
    number: int
    text: str


def load_chunks(folder: Path, size: int = 100, overlap: int = 20) -> list[Chunk]:
    """Number chunks from one within each nonempty UTF-8 file."""
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than size.")
    chunks = []
    for path in sorted(folder.glob("*.txt")):
        if path.is_symlink() or not path.is_file():
            continue
        words = path.read_text(encoding="utf-8-sig").split()
        for number, start in enumerate(range(0, len(words), size - overlap), 1):
            text = " ".join(words[start:start + size])
            chunks.append(Chunk(path.name, number, text))
            if start + size >= len(words):
                break
    return chunks
