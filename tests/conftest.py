import re
import zlib
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from docqa.ingest import load_corpus
from docqa.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = ROOT / "sample_docs"
QUESTIONS = ROOT / "evals" / "questions.jsonl"


class FakeEmbedder:
    """Deterministic stand-in for an embedding model.

    Words are mapped to "concepts" through a small synonym table, so paraphrases land close together,
    which is exactly the property of real embeddings that hybrid search relies on.
    """

    name = "fake-embed"
    CONCEPTS: ClassVar[dict[str, str]] = {
        "undo": "rollback", "revert": "rollback", "rollback": "rollback", "roll": "rollback",
        "login": "auth", "authentication": "auth", "sign-in": "auth",
        "paged": "page", "page": "page", "night": "page", "22": "page",
    }
    DIM = 512

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.DIM, dtype=np.float32)
        for w in re.findall(r"[a-z0-9-]+", text.lower()):
            v[zlib.crc32(self.CONCEPTS.get(w, w).encode()) % self.DIM] += 1
        return v

    def embed_documents(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class FakeChat:
    """Chat model that returns canned replies and records the prompts it received."""

    name = "fake-chat"

    def __init__(self, reply="Deployments happen on Tuesdays and Thursdays [1]."):
        self.reply = reply
        self.prompts = []

    def chat(self, messages):
        self.prompts.append(messages)
        return self.reply(messages) if callable(self.reply) else self.reply


@pytest.fixture(scope="session")
def chunks():
    return load_corpus(SAMPLE_DOCS)


@pytest.fixture
def bm25_retriever(chunks):
    return Retriever(chunks)


@pytest.fixture
def hybrid_retriever(chunks):
    return Retriever(chunks, embedder=FakeEmbedder())
