# Architecture

## Request flow

```
                 ┌──────────── Streamlit UI (ui/app.py) ───────────┐
 user ──────────►│                                                  │
                 └───────────────┐            ┌─────────────────────┘
 API client ──► FastAPI (analyst/api.py): request id, rate limit, typed errors, SSE
                                 │            │
                                 ▼            ▼
                    AnalystService (analyst/service.py)
                                 │
                                 ▼
          LangGraph state machine (analyst/graph.py)
   guard → plan → agent ⇄ tools → verify → answer
                    │
     ┌──────────────┼───────────────────┬────────────────────┐
     ▼              ▼                   ▼                    ▼
 search_filings  calculator      get_stock_quote    get_financial_metric
 (corrective     (safe AST,      (Yahoo Finance)    (SEC EDGAR XBRL,
  RAG, rag.py)    no eval)                            optional)
     │
     ▼
 KnowledgeBase (retrieval.py): BM25 + Qdrant vectors (Model2Vec) → RRF fusion
```

## Graph nodes

| Node | Does | If it fails |
|---|---|---|
| `guard` | Checks length, blocks prompt-injection patterns | Ends in `error` with a safe message; **no LLM call is made** |
| `plan` | Structured output: intent, tickers, sub-questions | Falls back to a keyword-based plan (finds tickers in the text) |
| `refuse` | Polite out-of-scope reply | — |
| `agent` | Tool-calling LLM with plan and citation rules in its system prompt | Provider error → classified (rate limit / config / unavailable) → `error` node |
| `tools` | LangGraph `ToolNode` runs the tool calls | Tool errors go back to the agent as messages, so it can recover |
| `verify` | Code checks that the answer cites passages and that a search returned each one; then an LLM checks the claims against the tool outputs | One revision round if unsupported; skipped if the verifier fails |
| `error` | Turns the stored error into the final message | — |

## Complex RAG (`search_filings`)

1. **Company filter.** The planner maps names to tickers ("Nvidia" → NVDA),
   and both indexes filter on them. This gave the biggest measured gain
   (+10 points hit@1, see [results/retrieval.md](results/retrieval.md)).
2. **Hybrid search.** BM25 for exact financial terms and numbers, plus
   vectors for paraphrases.
3. **Reciprocal Rank Fusion.** Merges the rankings without calibrating
   scores, and also merges multiple query variants.
4. **Relevance grading.** An LLM removes passages that don't help.
5. **Corrective loop.** If nothing is relevant, an LLM rewrites the query in
   10-K vocabulary and searches again (multi-query).
6. **Decomposition.** The planner splits comparisons into one sub-question
   per company. The agent searches each and combines the results.
7. **Grounded answers.** Citations with passage ids, then a fact-check.

## Error handling, layer by layer

| Layer | Mechanism |
|---|---|
| LLM calls | Retries with exponential backoff + jitter for **transient errors only** (rate limits, timeouts, 5xx), then **fallback models** (`LLM_FALLBACK_MODELS`) |
| Error types | `analyst/errors.py`: each has a stable `code`, HTTP status, `retryable` flag and a user-safe message |
| Provider errors | `classify_llm_exception` maps Groq/OpenAI/Anthropic errors onto those types by name, without importing every SDK |
| Tools | `ToolException` messages are written *for the model* ("write 1.5e9 for 1.5 billion"). Network calls have timeouts and retries |
| Optional steps | Grading, planning and verification degrade gracefully instead of failing the request |
| Agent loops | Recursion limit → `AgentLoopError` ("too many steps") |
| API | Exception handlers return `{"error": {code, message, retryable}, "request_id"}`; `Retry-After` on retryable errors; 422 for invalid input; per-client rate limit (429) |
| Observability | Request id on every log line (and in the `x-request-id` header), JSON logs (`LOG_JSON=true`), optional LangSmith tracing |

## Design choices

| Choice | Why |
|---|---|
| LangGraph instead of a single prebuilt agent | Explicit, testable control flow: guardrails, planning and verification are graph nodes, not hidden in prompts |
| `init_chat_model("provider:model")` | Switch provider with one setting. The same code runs on Groq, Gemini, OpenAI, Anthropic or Ollama |
| Model2Vec embeddings | NumPy only: works on Intel Macs and free CPU hosts, and embeds the 6.7k passages in under 2 seconds. Hybrid search makes up for lower embedding quality |
| In-memory Qdrant by default | No database to run. Set `QDRANT_URL` to switch to Qdrant Cloud without code changes |
| Scripted fake LLM in tests | 41 tests cover every graph path, error and fallback with no API key, and run in ~2 seconds in CI |
| Thread-based memory (`InMemorySaver`) | Follow-up questions keep context. Swap in a SQLite/Postgres checkpointer for persistence |
