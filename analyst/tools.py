"""Tools the agent can call.

Error-handling pattern: tools raise `ToolException` with a message written
*for the model* (what went wrong, what to try instead). LangGraph's ToolNode
turns it into a ToolMessage, so the agent can recover (fix its input, use
another tool, or explain the limit) instead of the whole request crashing.
"""

import ast
import math
import operator
import re
import time
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional, Tuple

import httpx
from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel, Field

from .config import Settings
from .log import get_logger
from .rag import CorrectiveRAG, format_passages

log = get_logger(__name__)

# --------------------------------------------------------------------- #
# Safe calculator: parses the expression into a syntax tree and evaluates
# only numbers and arithmetic. No eval(), so no code execution.
# --------------------------------------------------------------------- #
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt, "log": math.log}


def safe_eval(expression: str) -> float:
    # "$1,000,000" -> "1000000" (only commas used as thousands separators), "15%" -> "15/100".
    expression = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expression)
    expression = expression.replace("$", "").replace("%", "/100").strip()
    if len(expression) > 300:
        raise ToolException("Expression too long (max 300 characters).")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolException("Exponent too large (max 100).")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolException(
            "Unsupported expression. Use numbers, + - * / ** % ( ) and abs, round, min, max, sqrt, log. "
            "Write 1.5e9 for 1.5 billion.")

    try:
        tree = ast.parse(expression, mode="eval")
        return ev(tree)
    except ToolException:
        raise
    except ZeroDivisionError:
        raise ToolException("Division by zero. Check the numbers.")
    except (SyntaxError, TypeError, ValueError, OverflowError) as exc:
        raise ToolException(f"Could not evaluate {expression!r}: {exc}. Use plain numbers and operators "
                            "(write 1.5e9 for 1.5 billion) and retry.")


# --------------------------------------------------------------------- #
# SEC EDGAR: official reported numbers (XBRL "company concept" API)
# --------------------------------------------------------------------- #
METRICS: Dict[str, Tuple[List[str], str]] = {
    "revenue": (["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"], "USD"),
    "net_income": (["NetIncomeLoss"], "USD"),
    "operating_income": (["OperatingIncomeLoss"], "USD"),
    "research_and_development": (["ResearchAndDevelopmentExpense"], "USD"),
    "total_assets": (["Assets"], "USD"),
    "total_liabilities": (["Liabilities"], "USD"),
    "cash": (["CashAndCashEquivalentsAtCarryingValue"], "USD"),
    "eps_diluted": (["EarningsPerShareDiluted"], "USD/shares"),
}
MetricName = Literal[
    "revenue", "net_income", "operating_income", "research_and_development",
    "total_assets", "total_liabilities", "cash", "eps_diluted",
]


class EdgarClient:
    BASE = "https://data.sec.gov/api/xbrl/companyconcept"

    def __init__(self, user_agent: Optional[str], timeout: float, client: Optional[httpx.Client] = None):
        self.user_agent = user_agent
        self._client = client or httpx.Client(timeout=timeout, headers={"User-Agent": user_agent or ""})
        self._ciks: Optional[Dict[str, int]] = None

    def _get(self, url: str) -> dict:
        for attempt in range(3):
            try:
                r = self._client.get(url)
            except httpx.HTTPError as exc:
                if attempt == 2:
                    raise ToolException(f"SEC EDGAR is unreachable ({type(exc).__name__}). Use search_filings instead.")
                time.sleep(0.5 * 2 ** attempt)
                continue
            if r.status_code == 404:
                return {}
            if r.status_code in (429, 503) and attempt < 2:
                time.sleep(1.0 * 2 ** attempt)
                continue
            if r.status_code >= 400:
                raise ToolException(f"SEC EDGAR returned HTTP {r.status_code}. Use search_filings instead.")
            return r.json()
        raise ToolException("SEC EDGAR is rate-limiting us. Use search_filings instead.")

    def cik(self, ticker: str) -> int:
        if self._ciks is None:
            data = self._get("https://www.sec.gov/files/company_tickers.json")
            self._ciks = {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}
        try:
            return self._ciks[ticker.upper()]
        except KeyError:
            raise ToolException(f"Unknown ticker {ticker!r} at the SEC. Check the symbol.")

    def metric(self, ticker: str, metric: str, year: int) -> dict:
        if not self.user_agent:
            raise ToolException("The SEC tool is disabled (SEC_USER_AGENT not configured). Use search_filings.")
        concepts, unit = METRICS[metric]
        cik = self.cik(ticker)
        for concept in concepts:
            data = self._get(f"{self.BASE}/CIK{cik:010d}/us-gaap/{concept}.json")
            facts = data.get("units", {}).get(unit, [])
            # "frame" CY2023 = the value SEC aligned to calendar year 2023
            # (balance-sheet items use CY2023Q4I, an instant at year end).
            for frame in (f"CY{year}", f"CY{year}Q4I"):
                hits = [f for f in facts if f.get("frame") == frame]
                if hits:
                    f = max(hits, key=lambda x: x.get("filed", ""))
                    return {
                        "ticker": ticker.upper(), "metric": metric, "concept": concept,
                        "value": f["val"], "unit": unit, "period_start": f.get("start"),
                        "period_end": f["end"], "form": f.get("form"), "filed": f.get("filed"),
                    }
        raise ToolException(f"No {metric} reported by {ticker} for {year} in SEC XBRL data. "
                            "Try another year or search_filings.")


# --------------------------------------------------------------------- #
# Stock quotes (Yahoo Finance public chart endpoint, unofficial)
# --------------------------------------------------------------------- #
def fetch_quote(ticker: str, client: httpx.Client) -> dict:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker.upper()}?range=5d&interval=1d"
    try:
        r = client.get(url, headers={"User-Agent": "Mozilla/5.0 (filings-analyst)"})
    except httpx.HTTPError as exc:
        raise ToolException(f"Quote service unreachable ({type(exc).__name__}). Tell the user prices are unavailable.")
    if r.status_code == 404:
        raise ToolException(f"Unknown ticker {ticker!r}.")
    if r.status_code >= 400:
        raise ToolException(f"Quote service error (HTTP {r.status_code}). Tell the user prices are unavailable.")
    try:
        meta = r.json()["chart"]["result"][0]["meta"]
    except (KeyError, IndexError, TypeError, ValueError):
        raise ToolException(f"No quote data for {ticker!r}.")
    ts = datetime.fromtimestamp(meta["regularMarketTime"], tz=timezone.utc)
    return {
        "ticker": meta.get("symbol", ticker.upper()), "price": meta.get("regularMarketPrice"),
        "currency": meta.get("currency"), "as_of_utc": ts.strftime("%Y-%m-%d %H:%M"),
        "52w_high": meta.get("fiftyTwoWeekHigh"), "52w_low": meta.get("fiftyTwoWeekLow"),
    }


# --------------------------------------------------------------------- #
# Tool definitions
# --------------------------------------------------------------------- #
class SearchArgs(BaseModel):
    query: str = Field(description="A specific question or keywords to search the 10-K passages for.")
    tickers: Optional[List[str]] = Field(
        default=None, description="Limit the search to these company tickers, e.g. ['NVDA']. Strongly recommended.")


class MetricArgs(BaseModel):
    ticker: str = Field(description="Company ticker, e.g. AAPL")
    metric: MetricName
    year: int = Field(description="Calendar year, e.g. 2023", ge=2009, le=2100)


def make_tools(rag: CorrectiveRAG, settings: Settings, http: Optional[httpx.Client] = None) -> List[BaseTool]:
    http = http or httpx.Client(timeout=settings.http_timeout_s)
    edgar = EdgarClient(settings.sec_user_agent, settings.http_timeout_s)

    @tool(args_schema=SearchArgs, response_format="content_and_artifact")
    def search_filings(query: str, tickers: Optional[List[str]] = None):
        """Search 2023 annual reports (Form 10-K) of 69 US companies. Returns passages with ids to cite."""
        if not query.strip():
            raise ToolException("Empty query. Pass a specific question.")
        unknown = [t for t in (tickers or []) if t.upper() not in rag.kb.tickers]
        tickers = [t.upper() for t in (tickers or []) if t.upper() in rag.kb.tickers]
        result = rag.run(query, tickers)
        note = f"(Not in the knowledge base: {', '.join(unknown)}.)\n" if unknown else ""
        if not result.passages:
            return note + "No relevant passages found. Try other wording or check the company is covered.", []
        artifact = [{"id": d.metadata["id"], "source": d.metadata["source"], "text": d.page_content}
                    for d in result.passages]
        return note + format_passages(result.passages), artifact

    @tool
    def calculator(expression: str) -> str:
        """Evaluate arithmetic, e.g. '(60.9e9 - 26.97e9) / 26.97e9 * 100'. Use for every calculation."""
        value = safe_eval(expression)
        return f"{expression} = {value:,.6g}" if isinstance(value, float) else f"{expression} = {value:,}"

    @tool
    def get_stock_quote(ticker: str) -> str:
        """Latest stock price for a ticker (delayed market data, with its timestamp)."""
        q = fetch_quote(ticker, http)
        return (f"{q['ticker']}: {q['price']} {q['currency']} as of {q['as_of_utc']} UTC "
                f"(52-week range {q['52w_low']}–{q['52w_high']})")

    @tool(args_schema=MetricArgs)
    def get_financial_metric(ticker: str, metric: str, year: int) -> str:
        """Official reported number from SEC XBRL data (revenue, net income, assets...) for one year."""
        m = edgar.metric(ticker, metric, year)
        return (f"{m['ticker']} {metric} for {year}: {m['value']:,} {m['unit']} "
                f"(period {m['period_start'] or ''}–{m['period_end']}, source SEC {m['form']} filed {m['filed']}, "
                f"concept us-gaap:{m['concept']})")

    tools: List[BaseTool] = [search_filings, calculator, get_stock_quote]
    if settings.sec_user_agent:
        tools.append(get_financial_metric)
    for t in tools:
        t.handle_tool_error = True
    return tools
