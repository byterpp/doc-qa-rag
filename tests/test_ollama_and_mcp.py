"""Ollama client against a fake HTTP server, and the MCP server both in-process and over real stdio."""

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest
from conftest import SAMPLE_DOCS, FakeChat

from docqa.mcp_server import build_server
from docqa.ollama import Ollama, OllamaError
from docqa.retrieval import OllamaEmbedder


class FakeOllama(BaseHTTPRequestHandler):
    requests: ClassVar[list] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append((self.path, body))
        if body["model"] == "missing":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"model not found"}')
            return
        if self.path == "/api/embed":
            out = {"embeddings": [[float(len(t)), 1.0] for t in body["input"]]}
        else:
            out = {"message": {"content": "<think>hmm</think>Answer [1]."}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama():
    FakeOllama.requests = []
    httpd = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield Ollama(f"http://127.0.0.1:{httpd.server_port}")
    httpd.shutdown()


def test_embedder_adds_nomic_prefixes_and_batches(ollama):
    emb = OllamaEmbedder("nomic-embed-text", client=ollama, batch_size=2)
    vecs = emb.embed_documents(["a", "bb", "ccc"])
    assert vecs.shape == (3, 2)
    assert [len(r[1]["input"]) for r in FakeOllama.requests] == [2, 1]
    assert FakeOllama.requests[0][1]["input"][0] == "search_document: a"
    emb.embed_query("q")
    assert FakeOllama.requests[-1][1]["input"] == ["search_query: q"]


def test_chat_strips_thinking(ollama):
    assert ollama.chat("qwen3:8b", [{"role": "user", "content": "hi"}]) == "Answer [1]."


def test_missing_model_hint(ollama):
    with pytest.raises(OllamaError, match="ollama pull missing"):
        ollama.embed("missing", ["x"])


def test_ollama_not_running():
    with pytest.raises(OllamaError, match="Is it running"):
        Ollama("http://127.0.0.1:1", timeout=2).embed("m", ["x"])


def test_mcp_tools_in_process(bm25_retriever):
    server = build_server(bm25_retriever, FakeChat("Use `kestrel deploy rollback` [1]."))

    async def run():
        names = {t.name for t in await server.list_tools()}
        search = await server.call_tool("search_docs", {"query": "rollback of a deployment", "k": 2, "method": "bm25"})
        ask = await server.call_tool("ask_docs", {"question": "How do I roll back?"})
        return names, search, ask

    names, search, ask = asyncio.run(run())
    assert names == {"search_docs", "list_documents", "ask_docs"}
    hits = search.structured_content["result"]
    assert len(hits) == 2 and hits[0]["title"] == "Deployment Process > Rollback"
    assert ask.structured_content["sources"][0]["source"] == "deployment.md"


def test_mcp_over_stdio(tmp_path):
    """Start `docqa mcp` as a subprocess and talk to it like Claude Desktop would."""
    from mcp.client.client import Client
    from mcp.client.stdio import StdioServerParameters

    from docqa.cli import main

    assert main(["--no-embeddings", "--index", str(tmp_path / "idx"), "index", str(SAMPLE_DOCS)]) == 0
    src = str(SAMPLE_DOCS.parent / "src")  # works whether or not the package is pip-installed
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    params = StdioServerParameters(command=sys.executable, env=env, args=[
        "-m", "docqa.cli", "--no-embeddings", "--index", str(tmp_path / "idx"), "mcp", "--no-answers"])

    async def run():
        async with Client(params) as client:
            tools = await client.list_tools()
            result = await client.call_tool("search_docs", {"query": "SEV-1 acknowledge", "k": 1})
            return tools, result

    tools, result = asyncio.run(asyncio.wait_for(run(), timeout=60))
    assert {t.name for t in tools.tools} == {"search_docs", "list_documents"}
    assert result.structured_content["result"][0]["source"] == "oncall.md"
