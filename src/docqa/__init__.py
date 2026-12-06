"""docqa: local RAG over your documents, with citations, evaluation and an MCP server."""

from .answer import Answer, OllamaChat, answer_question
from .ingest import Chunk, load_corpus
from .retrieval import OllamaEmbedder, Retriever

__all__ = ["Answer", "Chunk", "OllamaChat", "OllamaEmbedder", "Retriever", "answer_question", "load_corpus"]
__version__ = "0.1.0"
