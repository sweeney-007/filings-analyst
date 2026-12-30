# Answer evaluation

270 held-out questions, answered end to end by the agent with an open model
(`Qwen/Qwen3-14B-AWQ`), then graded against the dataset's reference answers by a
larger model from another family (`Mistral-Small-24B-Instruct-2501-AWQ`).
Run on one Modal L4 GPU with `scripts/eval_modal.py`, December 2026.

Many questions in the dataset don't say which company they are about ("How much
did restructuring costs amount to?"), so each was asked twice: with the ticker
added, as a user would name the company, and exactly as written.

| metric | company named | as written |
|---|---|---|
| **correct (LLM judge)** | **90.0%** (95% interval 86% to 93%) | 68.1% (62% to 73%) |
| answers with citations | 98.1% | 90.0% |
| gold passage cited | 85.6% | 62.2% |
| errors | 0.0% | 0.0% |

## What running a real model changed

The first 30 questions were used for development (first with Qwen2.5-14B, then
Qwen3-14B) and are not in the table. They showed failures the scripted tests had missed: answers written without searching,
invented citations, and on-topic questions refused. The fixes: the first step on a
filings question must be a search, code rejects cited passages that no search
returned, and the planner refuses less.

Before and after the fixes, same model, same 270 questions:

| correct | before | after | difference (95% interval) |
|---|---|---|---|
| company named | 88.1% | 90.0% | +1.9 points (-0.7 to +4.4), not a clear gain |
| as written | 49.6% | 68.1% | +18.5 points (+13.0 to +24.1) |

Ten off-topic requests (recipes, poems, homework) were all still refused.

## Limits

- **The fact-check step rarely helps.** It let through 23 of the 27 wrong answers
  in the company-named run, and marked no final answer as unsupported. It checks
  against the passages that were found, so it can't notice that the search
  missed the right one.
- The judge is a model too. In a hand-read sample of 40 of its decisions, all 20
  answers marked correct looked right; a few marked wrong were arguably right.
- The passages the questions were written from are in the knowledge base, so this
  measures finding and using them, not reading a whole 10-K.
- 4 on-topic questions of 270 were still refused.
