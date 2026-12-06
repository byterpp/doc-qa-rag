from conftest import QUESTIONS, FakeChat

from docqa.answer import REFUSAL, answer_question, parse_citations
from docqa.evaluation import evaluate_answers, evaluate_retrieval, load_cases


def test_parse_citations():
    assert parse_citations("A [1]. B [2][3]. C [1, 4]. D [9].", 4) == ([1, 2, 3, 4], [9])
    assert parse_citations("no citations", 4) == ([], [])


def test_sources_are_numbered_in_prompt(bm25_retriever):
    chat = FakeChat()
    ans = answer_question("What days are production deployments allowed?", bm25_retriever, chat, k=3)
    prompt = chat.prompts[0][1]["content"]
    assert "[1] (deployment.md | Deployment Process > Release schedule)" in prompt
    assert ans.cited[0].chunk.title == "Deployment Process > Release schedule"
    assert ans.grounded


def test_hallucinated_citation_is_flagged(bm25_retriever):
    ans = answer_question("When are deployments?", bm25_retriever, FakeChat("Mondays [7]."), k=3)
    assert ans.invalid_citations == [7] and not ans.grounded


def test_uncited_answer_is_not_grounded(bm25_retriever):
    ans = answer_question("When are deployments?", bm25_retriever, FakeChat("On Mondays."), k=3)
    assert not ans.grounded


def test_refusal(bm25_retriever):
    ans = answer_question("Who is the CEO?", bm25_retriever, FakeChat(REFUSAL))
    assert ans.refused and ans.grounded


def test_no_hits_skips_the_model(bm25_retriever):
    chat = FakeChat()
    ans = answer_question("zzqx", bm25_retriever, chat)
    assert ans.refused and chat.prompts == []


def test_retrieval_eval_regression_guard(bm25_retriever):
    """BM25 alone on the sample corpus; fails if a change to chunking or tokenisation makes it worse."""
    m = evaluate_retrieval(bm25_retriever, load_cases(QUESTIONS), methods=("bm25",))["methods"]["bm25"]
    assert m["hit@5"] >= 0.85 and m["mrr"] >= 0.75


def test_answer_eval_scoring(bm25_retriever):
    cases = [c for c in load_cases(QUESTIONS) if c["id"] in {"telemetry_db", "ceo"}]

    def reply(messages):
        q = messages[1]["content"]
        return "Telemetry is stored in ClickHouse [1]." if "telemetry" in q.lower().split("question:")[-1] else REFUSAL

    report = evaluate_answers(bm25_retriever, FakeChat(reply), cases)
    assert report["accuracy"] == 1.0
    assert report["citation_accuracy"] == 1.0
    assert report["refusal_accuracy"] == 1.0
