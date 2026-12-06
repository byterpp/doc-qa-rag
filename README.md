# doc-qa-rag

[![tests](https://github.com/byterpp/doc-qa-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/byterpp/doc-qa-rag/actions/workflows/ci.yml)

Ask questions about a folder of documents and get answers **with citations**, running fully locally
with open models through [Ollama](https://ollama.com). The search is also exposed as an **MCP server**,
so Claude Desktop, IDE agents or any other MCP client can use it as a tool.

```
$ docqa ask "How do I undo a bad release?"

Run `kestrel deploy rollback --service <name>`; it restores the previous image and configuration
in under two minutes [1]. Database migrations are not rolled back automatically [1].

Sources:
  [1] deployment.md | Deployment Process > Rollback
```

*(Illustrative output. The exact wording depends on the model.)*

The focus of this project is not "call an LLM with some context". It is the parts that decide whether a RAG
system can be trusted: **retrieval quality you can measure**, **answers you can verify**, and **honest
"I don't know"** when the documents don't contain the answer.

## How it works

```mermaid
flowchart LR
    D[".md / .txt / .pdf"] --> C["Chunking by section"]
    C --> B["BM25 index"]
    C --> E["Embeddings (nomic-embed-text)"]
    Q["Question"] --> B & E
    B --> F["Reciprocal Rank Fusion"]
    E --> F
    F --> L["LLM (qwen3) with numbered sources"]
    L --> V["Citation check"]
    V --> A["Answer + sources"]
```

1. **Chunking.** Markdown is split along headings, so each chunk is one coherent section with a title like
   `Deployment Process > Rollback`. Long sections are split on paragraph boundaries with one paragraph of overlap.
2. **Hybrid retrieval.** BM25 (implemented from scratch) catches exact terms like `SEV-1` or `ClickHouse`.
   Embeddings catch paraphrases: *"undo a release"* → *rollback*, *"login system"* → *authentication*.
   The two rankings are merged with Reciprocal Rank Fusion, which needs no tuning of score scales.
3. **Grounded generation.** The model gets numbered sources and must cite them (`[2]`) or answer exactly
   *"I don't know based on the provided documents."*
4. **Citation check.** Citations are parsed and validated. An answer that cites a source that wasn't provided,
   or cites nothing at all, is flagged as unverified instead of being shown as fact.

## Evaluation

`evals/questions.jsonl` has 29 questions about the sample corpus: 26 answerable (each labelled with the
section that contains the answer) and 3 that the documents cannot answer. Many are deliberately
phrased differently from the documents (*"How much extra do I get paid when I'm paged in the middle of the night?"*).

**Retrieval**: is the right section found? Measured as Hit@k (right section in the top k) and MRR.

| method | hit@1 | hit@3 | hit@5 | mrr |
|---|---|---|---|---|
| bm25 | 0.77 | 0.81 | 0.89 | 0.80 |

BM25 alone already finds most answers but misses the paraphrased questions: *"undo a bad release"*,
*"change to the login system"*, *"paged in the middle of the night"*. Those are the cases embeddings
and hybrid search are for. Run `docqa eval` to add the dense and hybrid rows for your embedding model.

**Answers** (`docqa eval --answers`):
- **accuracy**: the answer contains the expected fact;
- **citation accuracy**: the answer cites the section that actually contains it;
- **grounded rate**: every answer either cites valid sources or refuses;
- **refusal accuracy**: the model says "I don't know" for the 3 unanswerable questions instead of inventing an answer.

## Quick start

```bash
git clone https://github.com/byterpp/doc-qa-rag
cd doc-qa-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

ollama pull nomic-embed-text      # embeddings, ~270 MB
ollama pull qwen3:8b              # answers, ~5 GB (qwen3:4b on weaker machines: add --model qwen3:4b)

docqa index sample_docs
docqa search "who approves changes to the login system?"
docqa ask "How long are audit logs kept?"
docqa eval                        # retrieval metrics for bm25 / dense / hybrid
docqa eval --answers --out report.json
```

Works without any model too, using keyword search only:

```bash
docqa --no-embeddings index sample_docs
docqa --no-embeddings search "rollback"
```

Use your own documents: `docqa index path/to/folder` (`.md`, `.txt`, `.pdf`).

## MCP server

```bash
docqa mcp                 # tools: search_docs, list_documents, ask_docs
docqa mcp --no-answers    # search only; let the client's own model write the answer
```

To use it from Claude Desktop, add to `claude_desktop_config.json` (adjust the paths):

```json
{
  "mcpServers": {
    "docqa": {
      "command": "C:\\path\\to\\doc-qa-rag\\.venv\\Scripts\\docqa.exe",
      "args": ["--index", "C:\\path\\to\\doc-qa-rag\\.docqa", "mcp", "--no-answers"]
    }
  }
}
```

The tools return typed, structured results (passage text, source file, section title, score),
so the calling agent can cite them.

## Design decisions

- **No RAG framework.** Chunking, BM25, fusion, prompting and citation checks are a few hundred lines of plain
  Python, so every step can be inspected, tested and explained. Dependencies: `numpy`, `pypdf`, `mcp`.
- **Local first.** Ollama for both embeddings and generation: free, private, works offline.
  `nomic-embed-text` needs `search_document:` / `search_query:` prefixes, which are added automatically.
- **Retrieval is evaluated separately from generation.** If an answer is wrong, the metrics show whether the
  right passage was never retrieved or the model ignored it.
- **The index remembers its embedding model** and refuses to be queried with a different one, which would
  silently return garbage.
- **Tests run without any model.** A fake embedder with a small synonym table reproduces the property that matters
  (paraphrases land close together), and a fake Ollama HTTP server tests the client. The MCP server is tested both
  in-process and as a real subprocess over stdio, the way Claude Desktop runs it.

## Tests

```bash
pytest -q
```

## Limitations and next steps

- Evaluation corpus is small (8 documents, 29 questions) and synthetic; the next step is a larger public dataset.
- A cross-encoder re-ranker on the top 20 hits would likely improve hit@1.
- Answer correctness is checked with keyword matching; an LLM-as-judge would handle paraphrased answers better.
- The index is rebuilt from scratch; incremental updates would matter for large document sets.

## Sample data

`sample_docs/` is a fictional engineering handbook of a made-up company ("Kestrel Robotics"), written for this
project so that the evaluation has a known ground truth.

## Project structure

```
src/docqa/
  ingest.py       loading and chunking documents
  retrieval.py    BM25, embeddings, Reciprocal Rank Fusion, index save/load
  answer.py       grounded prompting and citation checking
  evaluation.py   retrieval metrics (hit@k, MRR) and answer metrics
  mcp_server.py   MCP tools: search_docs, list_documents, ask_docs
  ollama.py       minimal Ollama HTTP client
  cli.py          docqa index / search / ask / eval / mcp
evals/            labelled questions
sample_docs/      fictional demo corpus
tests/            pytest suite
```
