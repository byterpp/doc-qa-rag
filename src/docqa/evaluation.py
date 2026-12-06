"""Evaluation of retrieval (does the right chunk come back?) and answers (correct, cited, honest?)."""

from __future__ import annotations

import json
from pathlib import Path

from .answer import ChatModel, answer_question
from .retrieval import METHODS, Retriever


def load_cases(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _is_relevant(chunk, case: dict) -> bool:
    return chunk.source == case["source"] and case["section"].lower() in chunk.title.lower()


def evaluate_retrieval(retriever: Retriever, cases: list[dict], methods: tuple[str, ...] = METHODS,
                       k: int = 5) -> dict:
    """Hit@1/3/5 and MRR per method, over answerable questions."""
    answerable = [c for c in cases if c["answerable"]]
    report: dict = {"num_questions": len(answerable), "methods": {}}
    for method in methods:
        ranks: list[int | None] = []
        misses = []
        for case in answerable:
            hits = retriever.search(case["question"], k=k, method=method)
            rank = next((h.rank for h in hits if _is_relevant(h.chunk, case)), None)
            ranks.append(rank)
            if rank != 1:
                misses.append({"id": case["id"], "rank": rank, "top1": hits[0].chunk.title if hits else None})
        n = len(ranks)
        report["methods"][method] = {
            "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
            "hit@3": round(sum(r is not None and r <= 3 for r in ranks) / n, 3),
            f"hit@{k}": round(sum(r is not None for r in ranks) / n, 3),
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
            "not_rank_1": misses,
        }
    return report


def evaluate_answers(retriever: Retriever, model: ChatModel, cases: list[dict], k: int = 4,
                     method: str = "hybrid", progress: bool = False) -> dict:
    """Per question: is the answer correct, does it cite the right source, does it refuse when it should?"""
    rows = []
    for case in cases:
        ans = answer_question(case["question"], retriever, model, k=k, method=method)
        low = ans.text.lower()
        if case["answerable"]:
            correct = any(kw.lower() in low for kw in case["answer_any"]) and not ans.refused
            cites_right_source = any(_is_relevant(h.chunk, case) for h in ans.cited)
            row = {"id": case["id"], "answerable": True, "correct": correct,
                   "cites_right_source": cites_right_source, "grounded": ans.grounded}
        else:
            row = {"id": case["id"], "answerable": False, "correct": ans.refused,
                   "cites_right_source": None, "grounded": ans.grounded}
        row["answer"] = ans.text
        rows.append(row)
        if progress:
            print(f"{'PASS' if row['correct'] else 'FAIL'}  {case['id']:<16} {ans.text[:70]!r}")

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    return {
        "model": model.name,
        "method": method,
        "accuracy": round(sum(r["correct"] for r in answerable) / max(len(answerable), 1), 3),
        "citation_accuracy": round(sum(r["cites_right_source"] for r in answerable) / max(len(answerable), 1), 3),
        "grounded_rate": round(sum(r["grounded"] for r in rows) / len(rows), 3),
        "refusal_accuracy": round(sum(r["correct"] for r in unanswerable) / max(len(unanswerable), 1), 3),
        "rows": rows,
    }


def format_retrieval_table(report: dict) -> str:
    keys = [k for k in next(iter(report["methods"].values())) if k != "not_rank_1"]
    lines = ["| method | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for method, m in report["methods"].items():
        lines.append(f"| {method} | " + " | ".join(f"{m[k]:.2f}" for k in keys) + " |")
    return "\n".join(lines)
