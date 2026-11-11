"""End-to-end answer quality with an LLM judge. Needs an API key.

    uv run python scripts/eval_answers.py --n 30

For each held-out question the full agent answers, then a judge model
compares the answer with the dataset's reference answer:
    correct      the answer contains the reference facts
    cited        the answer cites at least one passage id
    gold_cited   the cited passages include the passage the question came from
    latency      seconds per question

Keep --n small on free tiers (each question takes ~4-8 LLM calls).
"""

import argparse
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel  # noqa: E402

from analyst.config import get_settings  # noqa: E402
from analyst.llm import LLMProvider  # noqa: E402
from analyst.log import setup_logging  # noqa: E402
from analyst.service import AnalystService  # noqa: E402

JUDGE = """Compare a model answer with the reference answer to a question.

Question: {question}
Reference answer: {reference}
Model answer: {answer}

correct = true if the model answer states the key facts of the reference
(wording may differ; extra correct detail is fine; a refusal is incorrect)."""


class Judgement(BaseModel):
    correct: bool
    reason: str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--out", default="docs/results/answers.md")
    ap.add_argument("--sleep", type=float, default=2.0, help="pause between questions (rate limits)")
    args = ap.parse_args()

    s = get_settings()
    setup_logging("WARNING")
    svc = AnalystService(s)
    judge = LLMProvider(s).build(schema=Judgement)
    rows = [json.loads(line) for line in open(args.eval)][: args.n]

    results = []
    for i, r in enumerate(rows, 1):
        t0 = time.time()
        try:
            a = svc.ask(r["question"])
            answer, cited_ids, err = a.answer, re.findall(r"\[([A-Z.]+-[0-9a-f]{8})\]", a.answer), a.error
        except Exception as exc:  # count failures instead of stopping the run
            answer, cited_ids, err = "", [], {"code": type(exc).__name__}
        latency = time.time() - t0
        try:
            j = judge.invoke(JUDGE.format(question=r["question"], reference=r["answer"], answer=answer))
            correct = j.correct
        except Exception:
            correct = False
        results.append({"correct": correct, "cited": bool(cited_ids), "gold_cited": r["gold_id"] in cited_ids,
                        "error": bool(err), "latency": latency})
        print(f"{i:3d}/{len(rows)} correct={correct} cited={bool(cited_ids)} {latency:.1f}s  {r['question'][:70]}",
              flush=True)
        time.sleep(args.sleep)

    n = len(results)
    mean = lambda k: sum(x[k] for x in results) / n  # noqa: E731
    table = [
        "# Answer evaluation", "",
        f"{n} questions, model `{s.llm_model}`, judge = same model.", "",
        "| metric | value |", "|---|---|",
        f"| correct (LLM judge) | {mean('correct'):.1%} |",
        f"| answers with citations | {mean('cited'):.1%} |",
        f"| gold passage cited | {mean('gold_cited'):.1%} |",
        f"| errors | {mean('error'):.1%} |",
        f"| median latency | {statistics.median(x['latency'] for x in results):.1f}s |",
    ]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
