"""Measure retrieval quality on the held-out questions. No LLM or API key needed.

    uv run python scripts/eval_retrieval.py

For each question we know the passage that answers it ("gold"). We report:
    hit@k  share of questions whose gold passage is in the top k results
    MRR    mean of 1/rank of the gold passage (0 if not found in the top 10)

Each retriever is tested with and without a company filter. The filter
simulates the agent's planner correctly naming the company in the question.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyst.config import get_settings  # noqa: E402
from analyst.embeddings import Model2VecEmbeddings  # noqa: E402
from analyst.retrieval import KnowledgeBase, load_corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--out", default="docs/results/retrieval.md")
    args = ap.parse_args()

    s = get_settings()
    t0 = time.time()
    kb = KnowledgeBase(load_corpus(s.corpus_path), Model2VecEmbeddings(s.embed_model))
    build_s = time.time() - t0
    rows = [json.loads(line) for line in open(args.eval)]

    lines = [
        "# Retrieval evaluation",
        "",
        f"{len(rows)} held-out questions, {len(kb.docs):,} passages, embeddings `{s.embed_model}`.",
        f"Index built in {build_s:.1f}s on CPU.",
        "",
        "| retriever | company filter | hit@1 | hit@5 | hit@10 | MRR@10 | ms/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode in ("keyword", "vector", "hybrid"):
        for use_filter in (False, True):
            hits = {1: 0, 5: 0, 10: 0}
            rr = 0.0
            t0 = time.time()
            for r in rows:
                res = kb.search([r["question"]], k=10, candidates=20, mode=mode,
                                tickers=[r["ticker"]] if use_filter else None)
                ids = [d.metadata["id"] for d in res]
                if r["gold_id"] in ids:
                    rank = ids.index(r["gold_id"]) + 1
                    rr += 1 / rank
                    for k in hits:
                        hits[k] += rank <= k
            ms = (time.time() - t0) * 1000 / len(rows)
            n = len(rows)
            line = (f"| {mode} | {'yes' if use_filter else 'no'} | {hits[1] / n:.3f} | {hits[5] / n:.3f} "
                    f"| {hits[10] / n:.3f} | {rr / n:.3f} | {ms:.1f} |")
            lines.append(line)
            print(line, flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
