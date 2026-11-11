"""Download the 10-K dataset from Hugging Face and build the knowledge base.

    uv run python scripts/ingest.py

Writes:
    data/corpus.jsonl   one passage per line: id, text, ticker, year, source
    data/eval.jsonl     held-out questions with their gold passage id and answer

Dataset: virattt/financial-qa-10K (7,000 Q&A pairs from 2023 10-K filings of
69 US companies). Each row has a question, an answer and the filing passage
that answers it.
"""

import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def passage_id(ticker: str, text: str) -> str:
    return f"{ticker}-{hashlib.sha1(text.encode()).hexdigest()[:8]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--eval-size", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("virattt/financial-qa-10K", split="train")
    os.makedirs(args.out, exist_ok=True)

    corpus = {}
    rows = []
    for r in ds:
        text = " ".join(r["context"].split())
        year = int(r["filing"][:4]) if r["filing"][:4].isdigit() else None
        pid = passage_id(r["ticker"], text)
        corpus.setdefault(pid, {
            "id": pid, "text": text, "ticker": r["ticker"], "year": year,
            "source": f"{r['ticker']} {r['filing'].replace('_', ' ')}",
        })
        rows.append({"question": r["question"], "answer": r["answer"], "ticker": r["ticker"], "gold_id": pid})

    with open(os.path.join(args.out, "corpus.jsonl"), "w") as f:
        for doc in corpus.values():
            f.write(json.dumps(doc) + "\n")

    # The eval questions' passages stay in the corpus: we test whether the
    # system can find and use them, as in real use.
    random.Random(args.seed).shuffle(rows)
    with open(os.path.join(args.out, "eval.jsonl"), "w") as f:
        for r in rows[: args.eval_size]:
            f.write(json.dumps(r) + "\n")

    tickers = sorted({d["ticker"] for d in corpus.values()})
    print(f"{len(corpus):,} passages from {len(tickers)} companies -> {args.out}/corpus.jsonl")
    print(f"{min(args.eval_size, len(rows))} eval questions -> {args.out}/eval.jsonl")


if __name__ == "__main__":
    main()
