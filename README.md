# 📊 Filings Analyst

[![tests](https://github.com/sweeney-007/filings-analyst/actions/workflows/tests.yml/badge.svg)](https://github.com/sweeney-007/filings-analyst/actions/workflows/tests.yml)

**An LLM agent that answers questions about companies' annual reports
(SEC Form 10-K), with cited sources, live market data and a built-in
fact-check.** Built with LangGraph and LangChain, with the error handling,
tests and deployment setup of a production service.

> *"Compare Apple's and NVIDIA's R&D spending and how fast each grew."*
> → plans one sub-question per company → searches both filings → computes
> growth with a calculator tool → answers with citations like `[NVDA-3284af48]`
> → code checks the citations are real and a second LLM pass checks the claims.

## Why this matters

Annual reports are where public companies state their numbers and risks,
and they run to hundreds of pages. LLMs promise to make them easy to
question, but in finance a confident wrong number is worse than no answer.
[FinanceBench](https://arxiv.org/abs/2311.11944) found that GPT-4-Turbo
with a standard retrieval setup answered incorrectly or refused on 81% of
questions about public filings. This project shows the engineering that
narrows that gap: retrieval that finds the right company's passage, tools
for arithmetic and official figures instead of the model's memory,
citations that code checks against the search results, and a separate
fact-check pass before the answer is shown.

It follows recent work on retrieval and agents:

- **Retrieval-augmented generation** ([Lewis et al.](https://arxiv.org/abs/2005.11401))
  with the self-correcting variants that grade retrieved passages and
  retry with a rewritten query ([Corrective RAG](https://arxiv.org/abs/2401.15884),
  [Self-RAG](https://arxiv.org/abs/2310.11511)).
- **Tool-using agents** that interleave reasoning with actions
  ([ReAct](https://arxiv.org/abs/2210.03629)), here as an explicit
  LangGraph state machine so every step can be tested and every failure has
  a defined recovery path.
- **Verification before answering:** a fact-check pass over the draft, the
  same idea as checking generated code against tests, applied to text.
- **Measured, not assumed:** on this dataset, filtering by company mattered
  more than the choice of retriever (hit@5 0.81 to 0.93), and plain keyword
  search beat small embedding models, a reminder to benchmark retrieval on
  your own documents.

## Features

- **Agent as a LangGraph state machine**: guardrails → planner → tool-calling
  agent ⇄ tools → fact-check verifier, each a testable node
  ([architecture](docs/ARCHITECTURE.md))
- **Complex RAG**: company filters from the planner, hybrid BM25 + vector
  search, Reciprocal Rank Fusion, LLM relevance grading, corrective
  query rewriting, question decomposition, cited answers
- **Tool calling**: filing search, safe calculator (no `eval`), live stock
  quotes, official SEC EDGAR XBRL figures
- **Error handling**: typed errors with codes, retries only for transient
  failures, fallback models, tool errors the agent can recover from, graceful
  degradation of optional steps, step limits, user-safe messages
- **Any LLM provider**: Groq, Gemini, OpenAI, Anthropic or local Ollama,
  switched with one setting
- **Production API**: FastAPI with streaming (server-sent events), request
  ids, rate limiting, health/readiness checks, JSON logs, optional LangSmith
  tracing
- **Chat UI**: Streamlit, showing sources, tool steps and the fact-check result
- **Tested without API keys**: 44 tests drive every graph path with a
  scripted fake LLM, run in CI in seconds
- **Measured**: offline retrieval benchmark plus an LLM-judged answer
  benchmark

## Data

[`virattt/financial-qa-10K`](https://huggingface.co/datasets/virattt/financial-qa-10K)
on Hugging Face: 7,000 question/answer pairs from 2023 10-K filings of 69 US
companies (NVIDIA, Apple, Tesla, J&J, Costco...). The 6,761 unique filing
passages form the knowledge base. 300 held-out questions are used for
evaluation.

## Results

Retrieval, 300 held-out questions (no LLM needed, `scripts/eval_retrieval.py`):

| retriever | company filter | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| keyword (BM25) | no | 0.650 | 0.813 | 0.863 |
| vector (Model2Vec) | no | 0.537 | 0.770 | 0.820 |
| hybrid (RRF) | no | 0.627 | 0.807 | 0.873 |
| **hybrid (RRF)** | **yes** | **0.733** | **0.933** | **0.953** |

Takeaways: naming the company (which the planner does) is the biggest win.
On 10-K language, keyword search beats lightweight embeddings, and hybrid
search is the safe default. Full table: [docs/results/retrieval.md](docs/results/retrieval.md).

End-to-end answers, 270 held-out questions, with an open 14B model (Qwen3-14B) and
a separate, larger judge model (Mistral Small 24B):

| | correct | with citations |
|---|---|---|
| **question names the company** | **90.0%** (95% interval 86% to 93%) | 98.1% |
| question as written in the dataset, often without the company | 68.1% (62% to 73%) | 90.0% |

Running a real model exposed failures the scripted tests had missed: answers
written without searching, invented citations and on-topic questions refused.
Fixing them raised the as-written score from 49.6% to 68.1%; with the company
named, the change (88.1% to 90.0%) is within the margin of error. The LLM
fact-check is the weak spot: it approved 23 of the 27 wrong answers, because it
can't tell when the search missed the right passage. Details:
[docs/results/answers.md](docs/results/answers.md).

## Quickstart

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sweeney-007/filings-analyst.git && cd filings-analyst
uv sync
cp .env.example .env               # add a free GROQ_API_KEY from console.groq.com
uv run python scripts/ingest.py    # downloads the dataset, builds data/
uv run streamlit run ui/app.py     # chat UI
```

API:

```bash
uv run fastapi dev analyst/api.py
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "What are NVIDIA'"'"'s main supply chain risks?"}'
```

Tests and benchmarks:

```bash
uv run pytest -q
uv run python scripts/eval_retrieval.py
uv run python scripts/eval_answers.py --n 30 --name-company
modal run scripts/eval_modal.py --start 30 --n 270 --tag full   # open models on a Modal GPU
```

## Deployment

The `Dockerfile` builds the knowledge base and caches the embedding model at
build time, runs as a non-root user and serves the Streamlit UI on port 7860
(`fastapi run analyst/api.py` for the API instead). Set `GROQ_API_KEY` as a
secret. The API has `/health` and `/ready` endpoints.

## Project layout

```
analyst/
  config.py      settings from env / .env
  errors.py      typed errors and provider-error classification
  llm.py         any-provider model factory: retries, fallbacks
  retrieval.py   BM25 + Qdrant hybrid search, RRF
  rag.py         corrective RAG: grade, rewrite, retry
  tools.py       search, calculator, stock quote, SEC EDGAR
  graph.py       LangGraph agent: guard, plan, agent, tools, verify
  service.py     one entry point for API and UI; streaming
  api.py         FastAPI app
ui/app.py        Streamlit chat
scripts/         ingest, retrieval eval, answer eval
tests/           44 tests with a scripted fake LLM
docs/            architecture, results
```

*Information only, not investment advice.*

## License

MIT
