import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from analyst.config import Settings
from analyst.llm import LLMProvider
from analyst.retrieval import KnowledgeBase
from analyst.service import AnalystService
from tests.fakes import Script, ScriptedChatModel

DOCS = [
    ("NVDA-1", "NVDA", "Data Center revenue grew 217% driven by demand for accelerated computing and generative AI."),
    ("NVDA-2", "NVDA", "Research and development expenses were $8.68 billion, up 18% from a year ago."),
    ("NVDA-3", "NVDA", "We depend on TSMC to manufacture our GPUs; supply constraints are a key risk factor."),
    ("AAPL-1", "AAPL", "iPhone net sales were $200.6 billion, compared with $205.5 billion a year earlier."),
    ("AAPL-2", "AAPL", "Research and development expense was $29.9 billion in 2023."),
    ("TSLA-1", "TSLA", "Automotive revenue increased due to higher Model Y deliveries."),
]


@pytest.fixture
def kb():
    docs = [Document(page_content=t, metadata={"id": i, "ticker": tk, "year": 2023, "source": f"{tk} 2023 10K"})
            for i, tk, t in DOCS]
    return KnowledgeBase(docs, DeterministicFakeEmbedding(size=32))


@pytest.fixture
def settings():
    # No retries in tests (they would sleep); one fallback model.
    return Settings(_env_file=None, llm_model="fake:primary", llm_fallback_models=["fake:backup"],
                    llm_max_retries=1, sec_user_agent=None, rate_limit_per_minute=1000)


@pytest.fixture
def script():
    return Script()


@pytest.fixture
def quote_http():
    """Fake Yahoo Finance responses, so tests never touch the network."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "/chart/NVDA" in request.url.path:
            return httpx.Response(200, json={"chart": {"result": [{"meta": {
                "symbol": "NVDA", "regularMarketPrice": 186.64, "currency": "USD",
                "regularMarketTime": 1793998800, "fiftyTwoWeekHigh": 243.37, "fiftyTwoWeekLow": 164.27}}]}})
        if "/chart/DOWN" in request.url.path:
            raise httpx.ConnectError("network down")
        return httpx.Response(404, json={})

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def make_service(kb, settings, script, quote_http):
    def build(factory=None, **overrides):
        s = settings.model_copy(update=overrides)
        llm = LLMProvider(s, factory=factory or (lambda name: ScriptedChatModel(script=script, name_=name)))
        return AnalystService(settings=s, llm=llm, kb=kb, http=quote_http)

    return build
