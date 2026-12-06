"""Retrieval: BM25 (keywords), dense embeddings (meaning) and a hybrid of both.

BM25 is strong when the question uses the same words as the document ("SEV-1", "rollback");
embeddings are strong for paraphrases ("how much do I get paid for being on call?").
Hybrid search merges both rankings with Reciprocal Rank Fusion, which needs no score calibration.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np

from .ingest import Chunk
from .ollama import Ollama

STOPWORDS = set("""a an the and or of to in on for with by at from is are was were be been it its this that
these those as if not no do does did can could should would will i you we they he she my our your their what
which who whom how when where why there here than then so such into about over under up down out""".split())  # noqa: SIM905

METHODS = ("bm25", "dense", "hybrid")


_SUFFIXES = ("ments", "ment", "ing", "ed", "es", "s")


def stem(token: str) -> str:
    """Tiny suffix stripper so "deploy"/"deployments" and "Friday"/"Fridays" match. Not a full Porter stemmer."""
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


def chunk_document(c: Chunk) -> str:
    """Text that gets indexed: the section title carries a lot of signal, so it is included."""
    return f"{c.title}\n\n{c.text}"


# ---------------------------------------------------------------- embedders


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class OllamaEmbedder:
    """Local embeddings via Ollama. nomic-embed-text expects task prefixes, which are added automatically."""

    PREFIXES: ClassVar[dict[str, tuple[str, str]]] = {"nomic-embed-text": ("search_document: ", "search_query: ")}

    def __init__(self, model: str = "nomic-embed-text", client: Ollama | None = None, batch_size: int = 32):
        self.name = model
        self.client = client or Ollama()
        self.batch_size = batch_size
        self.doc_prefix, self.query_prefix = self.PREFIXES.get(model.split(":")[0], ("", ""))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        batches = [texts[i:i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        return np.vstack([self.client.embed(self.name, [self.doc_prefix + t for t in b]) for b in batches])

    def embed_query(self, text: str) -> np.ndarray:
        return self.client.embed(self.name, [self.query_prefix + text])[0]


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


# ---------------------------------------------------------------- BM25


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg_len = float(self.lens.mean()) if len(self.lens) else 0.0
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg_len))
        return out


# ---------------------------------------------------------------- retriever


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank_of_d)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, vectors: np.ndarray | None = None):
        self.chunks = chunks
        self.embedder = embedder
        self.bm25 = BM25([chunk_document(c) for c in chunks])
        if embedder is not None and vectors is None:
            vectors = embedder.embed_documents([chunk_document(c) for c in chunks])
        self.vectors = _normalize(vectors) if vectors is not None else None

    # -- ranking primitives (return chunk indices, best first)

    def _rank_bm25(self, query: str, n: int) -> list[int]:
        s = self.bm25.scores(query)
        return [int(i) for i in np.argsort(-s)[:n] if s[i] > 0]

    def _rank_dense(self, query: str, n: int) -> tuple[list[int], np.ndarray]:
        if self.vectors is None or self.embedder is None:
            raise RuntimeError("Dense search needs an index built with an embedding model")
        sims = self.vectors @ _normalize(self.embedder.embed_query(query))
        return [int(i) for i in np.argsort(-sims)[:n]], sims

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[Hit]:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method == "hybrid" and self.vectors is None:
            method = "bm25"  # graceful fallback when no embeddings are available
        pool = max(k * 4, 20)
        if method == "bm25":
            s = self.bm25.scores(query)
            ranked = [(i, float(s[i])) for i in self._rank_bm25(query, k)]
        elif method == "dense":
            idx, sims = self._rank_dense(query, k)
            ranked = [(i, float(sims[i])) for i in idx]
        else:
            ranked = rrf([self._rank_bm25(query, pool), self._rank_dense(query, pool)[0]])[:k]
        return [Hit(self.chunks[i], score, r) for r, (i, score) in enumerate(ranked, start=1)]

    # -- persistence

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks], indent=1))
        meta = {"embedder": self.embedder.name if self.embedder else None,
                "num_chunks": len(self.chunks), "fingerprint": corpus_fingerprint(self.chunks)}
        (path / "meta.json").write_text(json.dumps(meta, indent=2))
        if self.vectors is not None:
            np.save(path / "vectors.npy", self.vectors)

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> Retriever:
        path = Path(path)
        if not (path / "chunks.json").exists():
            raise FileNotFoundError(f"No index at {path}. Run `docqa index <folder>` first.")
        chunks = [Chunk(**d) for d in json.loads((path / "chunks.json").read_text())]
        meta = json.loads((path / "meta.json").read_text())
        vectors = np.load(path / "vectors.npy") if (path / "vectors.npy").exists() else None
        if vectors is not None and embedder is not None and meta["embedder"] != embedder.name:
            raise ValueError(f"Index was built with '{meta['embedder']}', not '{embedder.name}'. Re-index.")
        if vectors is not None and embedder is None:
            vectors = None  # can't embed queries without the model, so fall back to BM25
        return cls(chunks, embedder=embedder, vectors=vectors)


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.id.encode())
        h.update(c.text.encode())
    return h.hexdigest()[:16]
