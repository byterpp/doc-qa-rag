"""Loading documents and splitting them into chunks.

Markdown is split along headings first, so a chunk is a coherent section with a meaningful title
("Deployment Process > Rollback"). Sections longer than `max_chars` are split further on paragraph
boundaries with one paragraph of overlap, so a fact near a boundary is never cut in half.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass
class Chunk:
    id: str        # "<source>#<n>", stable across re-indexing of the same files
    source: str    # file path relative to the corpus root
    title: str     # "Document title > Section heading"
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _sections(text: str, fallback_title: str) -> list[tuple[str, str]]:
    """Split markdown into (title, body) pairs along #/##/### headings."""
    doc_title = fallback_title
    current: list[str] = []
    heading = ""
    out: list[tuple[str, str]] = []

    def flush():
        body = "\n".join(current).strip()
        if body:
            out.append((f"{doc_title} > {heading}" if heading else doc_title, body))

    for line in text.splitlines():
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            flush()
            current = []
            if len(m.group(1)) == 1:
                doc_title, heading = m.group(2).strip(), ""
            else:
                heading = m.group(2).strip()
        else:
            current.append(line)
    flush()
    return out


def _split_long(body: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    pieces, current = [], []
    for p in paragraphs:
        if current and sum(len(x) for x in current) + len(p) > max_chars:
            pieces.append("\n\n".join(current))
            current = [current[-1]]  # overlap: carry the last paragraph into the next piece
        current.append(p)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_text(text: str, source: str, max_chars: int = 1200) -> list[Chunk]:
    title = Path(source).stem.replace("_", " ").title()
    chunks = []
    for sec_title, body in _sections(text, title):
        for piece in _split_long(body, max_chars):
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, title=sec_title, text=piece))
    return chunks


def load_corpus(root: str | Path, max_chars: int = 1200) -> list[Chunk]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {root}")
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            chunks.extend(chunk_text(read_file(path), path.relative_to(root).as_posix(), max_chars))
    if not chunks:
        raise ValueError(f"No .md, .txt or .pdf documents found in {root}")
    return chunks
