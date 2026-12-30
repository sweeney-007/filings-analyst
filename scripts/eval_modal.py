"""Run scripts/eval_answers.py with open models on a Modal GPU, under a hard spending limit.

    modal run scripts/eval_modal.py --n 5 --tag try                # a few questions first
    modal run --detach scripts/eval_modal.py --n 100 --tag full
    ANALYST_DIR=path/to/older/analyst modal run ...                # evaluate another version
    modal volume get filings-eval out/ runs/modal/

One model answers, then a larger model from another family judges. Each is served by vLLM inside
the container, so nothing has a public address. Files go to the `filings-eval` volume and are
committed every 20 seconds, so a stopped run continues. Each container adds its time to a ledger
there, priced at the most it can cost; at the limit the job is stopped and new ones are refused.
"""
import json
import os
import signal
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

import modal

LIMIT_USD = 3.70                        # agreed cap is $4: the rest covers image builds
CPU, MEM_GB = 4, 32                     # upper limits, so the hourly price below is the most it can be
USD_PER_HOUR = 0.80 + CPU * 0.0473 + MEM_GB * 0.008
STARTUP_S = 90                          # added per container for time before our code runs

ANSWER = "Qwen/Qwen3-14B-AWQ"
JUDGE = "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ"

vol = modal.Volume.from_name("filings-eval", create_if_missing=True)
app = modal.App("filings-eval")
ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/")

# vLLM and the agent get separate environments, so the agent keeps its locked versions.
image = (modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.35.0")
         .pip_install("uv")
         .add_local_file(ROOT / "pyproject.toml", "/agent/pyproject.toml", copy=True)
         .add_local_file(ROOT / "uv.lock", "/agent/uv.lock", copy=True)
         .run_commands("cd /agent && uv sync --frozen --no-dev && uv pip install langchain-openai")
         .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1"})
         .add_local_dir(ROOT / os.environ.get("ANALYST_DIR", "analyst"), "/agent/analyst", ignore=["__pycache__"])
         .add_local_dir(ROOT / "data", "/agent/data")
         .add_local_file(ROOT / "scripts/eval_answers.py", "/agent/scripts/eval_answers.py"))


def spent() -> float:
    return sum(json.loads(p.read_text())["usd"] for p in Path("/vol/ledger").glob("*.json"))


@app.function(image=image, gpu="L4", cpu=(2, CPU), memory=(16 * 1024, MEM_GB * 1024), volumes={"/vol": vol},
              timeout=int(LIMIT_USD / USD_PER_HOUR * 3600), max_containers=1, retries=0, scaledown_window=2)
def step(name: str, start: int, n: int, tag: str, workers: int, wordings: str, data: str) -> int:
    t0 = time.time()
    Path("/vol/ledger").mkdir(exist_ok=True)
    entry = Path(f"/vol/ledger/{int(t0)}-{uuid.uuid4().hex[:6]}.json")

    def tick():
        entry.write_text(json.dumps({"step": name, "tag": tag,
                                     "usd": round((time.time() - t0 + STARTUP_S) / 3600 * USD_PER_HOUR, 4)}))
        vol.commit()
        if spent() >= LIMIT_USD:
            raise RuntimeError(f"stopped: ${spent():.2f} of ${LIMIT_USD} spent")

    tick()
    model = ANSWER if name == "answer" else JUDGE
    cmd = ["vllm", "serve", model, "--port", "8000", "--gpu-memory-utilization", "0.92"]
    cmd += (["--max-model-len", "16384", "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
             "--default-chat-template-kwargs", '{"enable_thinking": false}']
            if name == "answer" else ["--max-model-len", "4096"])
    log = open(f"/tmp/vllm_{name}.log", "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    env = {**os.environ, "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1", "OPENAI_API_KEY": "local",
           "LLM_MODEL": f"openai:{model}", "LLM_FALLBACK_MODELS": "[]", "LLM_TIMEOUT_S": "240"}
    try:
        while True:
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
                break
            except OSError:
                if server.poll() is not None or time.time() - t0 > 1200:
                    raise RuntimeError("vLLM did not start:\n" + Path(log.name).read_text()[-5000:])
                time.sleep(5)
                tick()
        print(f"{model} ready after {time.time() - t0:.0f}s", flush=True)
        for wording in wordings.split(","):
            p = subprocess.Popen(
                ["/agent/.venv/bin/python", "scripts/eval_answers.py", "--step", name, "--eval", data, "--start", str(start), "--n", str(n), "--sleep", "0",
                 "--workers", str(workers), "--raw", f"/vol/out/{tag}_{wording}.jsonl",
                 "--out", f"/vol/out/{tag}_{wording}.md", "--answer-model", ANSWER, "--judge-model", f"openai:{JUDGE}",
                 *(["--name-company"] if wording == "named" else [])], cwd="/agent", env=env)
            try:
                while p.poll() is None:
                    try:
                        p.wait(20)
                    except subprocess.TimeoutExpired:
                        pass
                    tick()
            finally:
                p.kill()
            if p.returncode:
                raise RuntimeError(f"eval_answers.py failed with exit code {p.returncode}")
    finally:
        try:
            os.killpg(server.pid, signal.SIGKILL)   # its child process holds the GPU memory
        except ProcessLookupError:
            pass
        server.wait()
        vol.commit()
    print(f"done, at most ${spent():.2f} spent so far", flush=True)
    return 0


@app.local_entrypoint()
def main(start: int = 0, n: int = 5, tag: str = "try", workers: int = 12, wordings: str = "named,asis",
         steps: str = "answer,judge", data: str = "data/eval.jsonl"):
    for name in steps.split(","):
        step.remote(name, start, n, tag, workers, wordings, data)
