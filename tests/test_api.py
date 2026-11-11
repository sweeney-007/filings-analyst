import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from analyst.api import create_app
from analyst.graph import Plan
from tests.fakes import tool_call


def client_for(service):
    return TestClient(create_app(service=service))


def test_health_and_ready(make_service):
    with client_for(make_service()) as c:
        assert c.get("/health").json() == {"status": "ok"}
        ready = c.get("/ready").json()
        assert ready["passages"] == 6 and "search_filings" in ready["tools"]


def test_ask_returns_answer_and_request_id(make_service, script):
    script.structured["Plan"].append(Plan(intent="calculation", tickers=[], sub_questions=["q"]))
    script.agent += [tool_call("calculator", {"expression": "2+2"}), AIMessage("4")]
    with client_for(make_service(verify_answers=False)) as c:
        r = c.post("/v1/ask", json={"question": "What is 2+2?"}, headers={"x-request-id": "abc123"})
    assert r.status_code == 200 and r.headers["x-request-id"] == "abc123"
    body = r.json()
    assert body["answer"] == "4" and body["steps"][0]["tool"] == "calculator"


def test_validation_error_for_empty_question(make_service):
    with client_for(make_service()) as c:
        assert c.post("/v1/ask", json={"question": ""}).status_code == 422


def test_rate_limit_returns_429_with_retry_after(make_service, script):
    svc = make_service(verify_answers=False)
    app = create_app(service=svc)
    app.state.limiter.per_minute = 1
    script.structured["Plan"].append(Plan(intent="filings", tickers=[], sub_questions=["q"]))
    script.agent.append(AIMessage("ok"))
    with TestClient(app) as c:
        assert c.post("/v1/ask", json={"question": "a?"}).status_code == 200
        r = c.post("/v1/ask", json={"question": "b?"})
    assert r.status_code == 429 and r.headers["retry-after"] == "30"
    assert r.json()["error"]["code"] == "rate_limited"


def test_stream_emits_progress_and_final(make_service, script):
    script.structured["Plan"].append(Plan(intent="calculation", tickers=[], sub_questions=["q"]))
    script.agent += [tool_call("calculator", {"expression": "6*7"}), AIMessage("42")]
    with client_for(make_service(verify_answers=False)) as c:
        with c.stream("POST", "/v1/ask/stream", json={"question": "6 times 7?"}) as r:
            events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    nodes = [e["node"] for e in events if e["type"] == "node"]
    assert nodes[:3] == ["guard", "plan", "agent"] and "tools" in nodes
    assert events[-1]["type"] == "final" and events[-1]["answer"] == "42"
