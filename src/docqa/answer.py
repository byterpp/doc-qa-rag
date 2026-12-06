"""Answer generation grounded in retrieved chunks, with checked citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .ollama import Ollama
from .retrieval import Hit, Retriever

REFUSAL = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered sources provided by the user.

Rules:
- Cite every factual sentence with the number of its source in square brackets, e.g. [2]. Multiple: [1][3].
- If the sources do not contain the answer, reply with exactly: {REFUSAL}
- Do not use outside knowledge. Do not guess.
- Be concise: answer in 1-4 sentences."""


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict]) -> str: ...


class OllamaChat:
    def __init__(self, model: str = "qwen3:8b", client: Ollama | None = None):
        self.name = model
        self.client = client or Ollama()

    def chat(self, messages: list[dict]) -> str:
        return self.client.chat(self.name, messages)


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    cited: list[Hit] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return REFUSAL.lower().rstrip(".") in self.text.lower()

    @property
    def grounded(self) -> bool:
        """An answer is grounded if it refuses, or cites at least one source and no non-existent ones."""
        return self.refused or (bool(self.cited) and not self.invalid_citations)


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.source} | {h.chunk.title})\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def parse_citations(text: str, num_sources: int) -> tuple[list[int], list[int]]:
    nums = sorted({int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text) for n in group.split(",")})
    valid = [n for n in nums if 1 <= n <= num_sources]
    invalid = [n for n in nums if not 1 <= n <= num_sources]
    return valid, invalid


def answer_question(question: str, retriever: Retriever, model: ChatModel, k: int = 4,
                    method: str = "hybrid") -> Answer:
    hits = retriever.search(question, k=k, method=method)
    if not hits:
        return Answer(question, REFUSAL, hits)
    text = model.chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"},
    ])
    valid, invalid = parse_citations(text, len(hits))
    return Answer(question, text, hits, cited=[hits[n - 1] for n in valid], invalid_citations=invalid)
