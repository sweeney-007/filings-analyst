"""End-to-end answer quality with an LLM judge. Needs an LLM (see .env.example).

    uv run python scripts/eval_answers.py --n 30 --name-company

For each held-out question the full agent answers, then a judge model
compares the answer with the dataset's reference answer:
    correct      the answer contains the reference facts
    cited        the answer cites at least one passage id
    gold_cited   the cited passages include the passage the question came from
    latency      seconds per question

Many questions in the dataset don't say which company they are about ("How much
did restructuring costs amount to?"). --name-company adds the ticker, as a user would.

Answers are saved as they arrive, so an interrupted run continues. Use --judge-model
to grade with a different model from the one that answered; --step runs one half.
Keep --n small on free tiers (each question takes ~4-8 LLM calls).
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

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
(wording may differ; extra correct detail is fine; a refusal is incorrect).
Give the reason first, in one sentence."""

CITATION = re.compile(r"\b([A-Z][A-Z.\-]*-[0-9a-f]{8})\b")


class Judgement(BaseModel):
    reason: str
    correct: bool


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def answer_one(svc, i, row, name_company):
    question = f"{row['ticker']}: {row['question']}" if name_company else row["question"]
    t0 = time.time()
    try:
        a = svc.ask(question)
        out = {"answer": a.answer, "error": a.error, "plan": a.plan, "verdict": a.verdict, "steps": a.steps}
    except Exception as exc:  # count failures instead of stopping the run
        out = {"answer": "", "error": {"code": type(exc).__name__, "message": str(exc)[:500]},
               "plan": None, "verdict": None, "steps": []}
    return {"i": i, "asked": question, **row, "reference": row["answer"], **out, "latency": time.time() - t0}


def judge_one(judge, r):
    if not r["answer"] or r["error"]:
        return {**r, "correct": False, "reason": "no answer", "judge_error": False}
    try:
        j = judge.invoke(JUDGE.format(question=r["asked"], reference=r["reference"], answer=r["answer"]))
        return {**r, "correct": j.correct, "reason": j.reason, "judge_error": False}
    except Exception as exc:  # not the agent's fault, so reported separately
        return {**r, "correct": False, "reason": f"{type(exc).__name__}: {exc}"[:500], "judge_error": True}


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def report(rows, model, judge_model, name_company):
    n = len(rows)
    share = lambda f: sum(map(f, rows)) / n  # noqa: E731
    cited = lambda r: set(CITATION.findall(r["answer"]))  # noqa: E731
    lo, hi = wilson(sum(r["correct"] for r in rows), n)
    return "\n".join([
        "# Answer evaluation", "",
        f"{n} questions ({'company named' if name_company else 'as written in the dataset'}), "
        f"model `{model}`, judge `{judge_model}`.", "",
        "| metric | value |", "|---|---|",
        f"| correct (LLM judge) | {share(lambda r: r['correct']):.1%} (95% interval {lo:.0%} to {hi:.0%}) |",
        f"| answers with citations | {share(lambda r: bool(cited(r))):.1%} |",
        f"| gold passage cited | {share(lambda r: r['gold_id'] in cited(r)):.1%} |",
        f"| errors | {share(lambda r: bool(r['error'])):.1%} |",
        f"| judge failures | {share(lambda r: r['judge_error']):.1%} |",
        f"| median latency | {statistics.median(r['latency'] for r in rows):.1f}s |",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--start", type=int, default=0, help="skip the first questions")
    ap.add_argument("--eval", default="data/eval.jsonl")
    ap.add_argument("--out", default="docs/results/answers.md")
    ap.add_argument("--raw", default="runs/answers.jsonl", help="every answer, saved as it arrives")
    ap.add_argument("--step", choices=["all", "answer", "judge"], default="all")
    ap.add_argument("--judge-model", help="default: the model that answers")
    ap.add_argument("--answer-model", help="name to report, when --step judge runs with other settings")
    ap.add_argument("--name-company", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="questions at once")
    ap.add_argument("--sleep", type=float, default=2.0, help="pause after each question (rate limits)")
    args = ap.parse_args()

    s = get_settings()
    setup_logging("WARNING")
    rows = list(enumerate(read_jsonl(args.eval)))[args.start : args.start + args.n]

    if args.step in ("all", "answer"):
        done = {r["i"] for r in read_jsonl(args.raw)}
        todo = [(i, r) for i, r in rows if i not in done]
        svc = AnalystService(s)
        os.makedirs(os.path.dirname(args.raw) or ".", exist_ok=True)

        def work(item):
            out = answer_one(svc, *item, args.name_company)
            time.sleep(args.sleep)
            return out

        with ThreadPoolExecutor(args.workers) as pool, open(args.raw, "a") as f:
            for k, job in enumerate(as_completed([pool.submit(work, t) for t in todo]), 1):
                r = job.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{k:3d}/{len(todo)} {r['latency']:5.1f}s error={bool(r['error'])}  {r['asked'][:80]}", flush=True)

    if args.step in ("all", "judge"):
        judge_model = args.judge_model or s.llm_model
        judge = LLMProvider(s.model_copy(update={"llm_model": judge_model, "llm_fallback_models": []})).build(
            schema=Judgement)
        answers = sorted((r for r in read_jsonl(args.raw) if r["i"] in dict(rows)), key=lambda r: r["i"])
        with ThreadPoolExecutor(args.workers) as pool:
            judged = list(pool.map(lambda r: judge_one(judge, r), answers))
        with open(args.raw.replace(".jsonl", "_judged.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in judged)
        text = report(judged, args.answer_model or s.llm_model, judge_model, args.name_company)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
        print(text)


if __name__ == "__main__":
    main()
