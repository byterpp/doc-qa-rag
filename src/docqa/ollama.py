"""Minimal Ollama client (chat + embeddings) over plain HTTP: no extra dependencies."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

import numpy as np


class OllamaError(RuntimeError):
    pass


class Ollama:
    def __init__(self, host: str | None = None, timeout: float = 300):
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(f"{self.host}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code == 404 and "not found" in detail:
                raise OllamaError(f"Model '{payload.get('model')}' is not downloaded. "
                                  f"Run: ollama pull {payload.get('model')}") from e
            raise OllamaError(f"Ollama error {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise OllamaError(f"Can't reach Ollama at {self.host}. Is it running? ({e.reason})") from e

    def embed(self, model: str, texts: list[str]) -> np.ndarray:
        data = self._post("/api/embed", {"model": model, "input": texts})
        return np.asarray(data["embeddings"], dtype=np.float32)

    def chat(self, model: str, messages: list[dict], num_ctx: int = 8192) -> str:
        data = self._post("/api/chat", {"model": model, "messages": messages, "stream": False,
                                        "options": {"temperature": 0, "num_ctx": num_ctx}})
        text = data.get("message", {}).get("content") or ""
        # Reasoning models (e.g. Qwen3) may wrap their thinking in <think> tags; keep only the answer.
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
