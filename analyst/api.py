"""REST API.

    uv run fastapi dev analyst/api.py          # development, auto-reload
    uv run fastapi run analyst/api.py          # production

Endpoints:
    POST /v1/ask          question -> answer, citations, steps, verdict
    POST /v1/ask/stream   the same as server-sent events (progress, tokens, final)
    GET  /health          liveness: the process is up
    GET  /ready           readiness: knowledge base and model are loaded
"""

import json
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Deque, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import get_settings
from .errors import AnalystError, RateLimitedError
from .log import get_logger, request_id_var, setup_logging

log = get_logger("analyst.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000, examples=["What drove NVIDIA's revenue growth?"])
    thread_id: Optional[str] = Field(default=None, max_length=100,
                                     description="Reuse to keep conversation memory across questions")


class SlidingWindowLimiter:
    """In-memory per-client rate limit. Use Redis or the gateway when running several replicas."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        if self.per_minute <= 0:
            return
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            raise RateLimitedError(f"client {key} over {self.per_minute}/min")
        q.append(now)


def create_app(service=None) -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            from .service import AnalystService

            app.state.service = AnalystService(settings)
        yield

    app = FastAPI(title="Filings Analyst API", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.limiter = SlidingWindowLimiter(settings.rate_limit_per_minute)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        t0 = time.time()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["x-request-id"] = rid
        log.info("%s %s -> %s in %d ms", request.method, request.url.path, response.status_code,
                 (time.time() - t0) * 1000, extra={"data": {"path": request.url.path, "status": response.status_code}})
        return response

    @app.exception_handler(AnalystError)
    async def analyst_error(request: Request, exc: AnalystError):
        log.warning("request failed: %s (%s)", exc.code, exc.detail)
        headers = {"Retry-After": "30"} if exc.retryable else None
        return JSONResponse(status_code=exc.status, headers=headers,
                            content={"error": exc.to_dict(), "request_id": request_id_var.get()})

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"error": AnalystError().to_dict(),
                                                      "request_id": request_id_var.get()})

    def client_key(request: Request) -> str:
        return request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown").split(",")[0]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        svc = request.app.state.service
        return {"status": "ready", "passages": len(svc.kb.docs), "companies": len(svc.kb.tickers),
                "model": svc.settings.llm_model, "fallbacks": svc.settings.llm_fallback_models,
                "tools": [t.name for t in svc.tools]}

    @app.post("/v1/ask")
    def ask(body: AskRequest, request: Request):
        request.app.state.limiter.check(client_key(request))
        return request.app.state.service.ask(body.question, body.thread_id).to_dict()

    @app.post("/v1/ask/stream")
    async def ask_stream(body: AskRequest, request: Request):
        request.app.state.limiter.check(client_key(request))
        svc = request.app.state.service

        async def events():
            async for event in svc.astream(body.question, body.thread_id):
                yield f"data: {json.dumps(event, default=str)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
