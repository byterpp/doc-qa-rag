"""MCP server: exposes the document search to any MCP client (Claude Desktop, IDE agents, other agents).

    docqa mcp --index .docqa

The client starts this process and talks to it over stdio using the Model Context Protocol.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from typing_extensions import TypedDict  # typing.TypedDict breaks pydantic on Python < 3.12

from .answer import ChatModel, answer_question
from .retrieval import Retriever

INSTRUCTIONS = """Search an internal document collection. Use search_docs to find relevant passages and cite
the returned `source` and `title` when you use them. Use ask_docs for a ready-made answer with citations."""


class Passage(TypedDict):
    rank: int
    source: str
    title: str
    text: str
    score: float


class Document(TypedDict):
    source: str
    sections: list[str]


class SourceRef(TypedDict):
    source: str
    title: str


class AskResult(TypedDict):
    answer: str
    refused: bool
    sources: list[SourceRef]


def build_server(retriever: Retriever, chat_model: ChatModel | None = None) -> MCPServer:
    server = MCPServer(name="docqa", instructions=INSTRUCTIONS)

    @server.tool()
    def search_docs(query: str, k: int = 5, method: str = "hybrid") -> list[Passage]:
        """Search the documents. Returns the k most relevant passages with source file and section title.

        method: "hybrid" (default, best overall), "bm25" (exact keywords) or "dense" (meaning).
        """
        k = max(1, min(k, 20))
        return [{"rank": h.rank, "source": h.chunk.source, "title": h.chunk.title, "text": h.chunk.text,
                 "score": round(h.score, 4)} for h in retriever.search(query, k=k, method=method)]

    @server.tool()
    def list_documents() -> list[Document]:
        """List indexed documents and their sections."""
        docs: dict[str, list[str]] = {}
        for c in retriever.chunks:
            docs.setdefault(c.source, []).append(c.title)
        return [{"source": s, "sections": t} for s, t in docs.items()]

    if chat_model is not None:
        @server.tool()
        def ask_docs(question: str) -> AskResult:
            """Answer a question using only the documents. Returns the answer and the sources it cites."""
            ans = answer_question(question, retriever, chat_model)
            return {"answer": ans.text, "refused": ans.refused,
                    "sources": [{"source": h.chunk.source, "title": h.chunk.title} for h in ans.cited]}

    return server
