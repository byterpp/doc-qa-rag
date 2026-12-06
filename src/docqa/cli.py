"""Command-line interface.

    docqa index sample_docs                 # chunk + embed documents, save index to .docqa/
    docqa search "how do I roll back?"      # retrieval only
    docqa ask "how do I roll back?"         # retrieval + grounded answer with citations
    docqa eval                              # retrieval metrics (+ answer metrics with --answers)
    docqa mcp                               # run as an MCP server over stdio
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .answer import OllamaChat, answer_question
from .evaluation import evaluate_answers, evaluate_retrieval, format_retrieval_table, load_cases
from .ingest import load_corpus
from .ollama import OllamaError
from .retrieval import METHODS, OllamaEmbedder, Retriever

DEFAULT_EVALS = Path(__file__).resolve().parents[2] / "evals" / "questions.jsonl"


def _embedder(args):
    return None if args.no_embeddings else OllamaEmbedder(args.embed_model)


def cmd_index(args) -> None:
    t0 = time.perf_counter()
    chunks = load_corpus(args.folder, max_chars=args.max_chars)
    retriever = Retriever(chunks, embedder=_embedder(args))
    retriever.save(args.index)
    n_docs = len({c.source for c in chunks})
    emb = "no embeddings (BM25 only)" if args.no_embeddings else f"embeddings: {args.embed_model}"
    print(f"Indexed {n_docs} documents -> {len(chunks)} chunks ({emb}) in {time.perf_counter() - t0:.1f}s "
          f"-> {args.index}", file=sys.stderr)


def _load(args) -> Retriever:
    return Retriever.load(args.index, embedder=_embedder(args))


def cmd_search(args) -> None:
    for h in _load(args).search(args.query, k=args.k, method=args.method):
        print(f"{h.rank}. [{h.score:.3f}] {h.chunk.source} | {h.chunk.title}")
        print("   " + h.chunk.text[:200].replace("\n", " ") + ("..." if len(h.chunk.text) > 200 else ""))


def cmd_ask(args) -> None:
    ans = answer_question(args.question, _load(args), OllamaChat(args.model), k=args.k, method=args.method)
    print(f"\n{ans.text}\n")
    if ans.cited:
        print("Sources:")
        for i, h in enumerate(ans.hits, 1):
            if h in ans.cited:
                print(f"  [{i}] {h.chunk.source} | {h.chunk.title}")
    if ans.invalid_citations:
        print(f"WARNING: answer cites sources that don't exist: {ans.invalid_citations}", file=sys.stderr)
    elif not ans.grounded:
        print("WARNING: answer has no citations; treat it as unverified.", file=sys.stderr)


def cmd_eval(args) -> None:
    retriever = _load(args)
    cases = load_cases(args.questions)
    methods = ("bm25",) if retriever.vectors is None else METHODS
    report = {"retrieval": evaluate_retrieval(retriever, cases, methods=methods)}
    print(f"Retrieval ({report['retrieval']['num_questions']} questions)\n")
    print(format_retrieval_table(report["retrieval"]))
    if args.answers:
        print(f"\nAnswers ({args.model}, {len(cases)} questions)\n")
        ans = evaluate_answers(retriever, OllamaChat(args.model), cases, method=args.method, progress=True)
        report["answers"] = ans
        print(f"\naccuracy {ans['accuracy']:.0%} | cites right source {ans['citation_accuracy']:.0%} | "
              f"grounded {ans['grounded_rate']:.0%} | refuses when it should {ans['refusal_accuracy']:.0%}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nSaved -> {args.out}")


def cmd_mcp(args) -> None:
    from .mcp_server import build_server

    chat = None if args.no_answers else OllamaChat(args.model)
    build_server(_load(args), chat).run("stdio")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="docqa", description="Ask questions about your documents, with citations.")
    p.add_argument("--index", default=".docqa", help="Index directory (default: .docqa)")
    p.add_argument("--embed-model", default="nomic-embed-text", help="Ollama embedding model")
    p.add_argument("--model", default="qwen3:8b", help="Ollama chat model for answers")
    p.add_argument("--no-embeddings", action="store_true", help="Keyword search only; no Ollama needed")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="Index a folder of .md/.txt/.pdf files")
    s.add_argument("folder")
    s.add_argument("--max-chars", type=int, default=1200)
    s.set_defaults(fn=cmd_index)

    for name, fn, arg in (("search", cmd_search, "query"), ("ask", cmd_ask, "question")):
        s = sub.add_parser(name)
        s.add_argument(arg)
        s.add_argument("-k", type=int, default=4 if name == "ask" else 5)
        s.add_argument("--method", choices=METHODS, default="hybrid")
        s.set_defaults(fn=fn)

    s = sub.add_parser("eval", help="Evaluate retrieval (and optionally answers)")
    s.add_argument("--questions", default=str(DEFAULT_EVALS))
    s.add_argument("--answers", action="store_true", help="Also evaluate generated answers (slower)")
    s.add_argument("--method", choices=METHODS, default="hybrid", help="Retrieval method used for answers")
    s.add_argument("--out", default=None, help="Save the full report as JSON")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("mcp", help="Run as an MCP server over stdio")
    s.add_argument("--no-answers", action="store_true", help="Expose search only, no ask_docs tool")
    s.set_defaults(fn=cmd_mcp)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except (OllamaError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
