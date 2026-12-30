"""The agent as a LangGraph state machine.

    START → guard ──blocked──────────────────────────────► error → END
              │
              ▼
            plan ──out of scope──► refuse → END
              │
              ▼
     ┌───► agent ──tool calls──► tools ──┐
     │       │  ▲                        │
     │       │  └────────────────────────┘
     │       ▼ final answer
     │    verify ──supported (or checked twice)──► END
     │       │
     └───────┘ unsupported: send feedback, revise once

Every node catches its own failures: a failing optional step (planning,
verification) degrades gracefully, and a failing required step (the agent's
LLM call) ends in a clean `error` node with a user-safe message.
"""

import json
import re
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from . import prompts
from .config import Settings
from .errors import AnalystError, GuardrailError, InvalidInputError, classify_llm_exception
from .llm import LLMProvider
from .log import get_logger

log = get_logger(__name__)

FACT_CHECKER = "fact_checker"
_CITED_ID = re.compile(r"\b[A-Z][A-Z.\-]*-[0-9a-f]+\b")


# --------------------------------------------------------------------- #
# State and structured outputs
# --------------------------------------------------------------------- #
class AgentState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    question: str
    plan: Optional[Dict[str, Any]]
    verify_attempts: int
    verdict: Optional[Dict[str, Any]]
    error: Optional[Dict[str, Any]]


class Plan(BaseModel):
    intent: Literal["filings", "market_data", "calculation", "mixed", "out_of_scope"]
    tickers: List[str] = Field(default_factory=list)
    sub_questions: List[str] = Field(default_factory=list)


class Verdict(BaseModel):
    supported: bool = Field(description="True if every factual claim is supported by the sources")
    issues: List[str] = Field(default_factory=list, description="unsupported or wrong claims, if any")


# --------------------------------------------------------------------- #
# Guardrails
# --------------------------------------------------------------------- #
_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)|disregard (the )?(system|previous)"
    r"|reveal (your|the) (system )?prompt|you are now (?!analy)|act as (?!an? (financial|analyst))"
    r"|developer mode|jailbreak",
    re.IGNORECASE,
)


def check_input(question: str, max_chars: int) -> None:
    if not question or not question.strip():
        raise InvalidInputError("empty question")
    if len(question) > max_chars:
        raise InvalidInputError(f"question has {len(question)} chars (max {max_chars})",
                                user_message=f"Please keep questions under {max_chars} characters.")
    if _INJECTION.search(question):
        raise GuardrailError("prompt-injection pattern", user_message=(
            "That looks like an attempt to change my instructions. "
            "I can only answer questions about companies and their filings."))


def heuristic_plan(question: str, tickers: Sequence[str]) -> Plan:
    """Fallback when the planner LLM fails: find tickers mentioned literally."""
    found = [t for t in tickers if re.search(rf"\b{re.escape(t)}\b", question)]
    return Plan(intent="filings", tickers=found, sub_questions=[question])


def current_turn(messages: Sequence[AnyMessage]) -> List[AnyMessage]:
    """Messages since the user's latest question (feedback messages don't count)."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and m.name != FACT_CHECKER:
            return list(messages[i:])
    return list(messages)


def cited_ids(answer: str) -> List[str]:
    """Passage ids inside square brackets, e.g. [NVDA-3284af48] or [NVDA-1, NVDA-2]."""
    return [i for group in re.findall(r"\[([^\]]+)\]", answer) for i in _CITED_ID.findall(group)]


def needs_filings(state: AgentState) -> bool:
    return (state.get("plan") or {}).get("intent") in ("filings", "mixed")


def tool_error_handler(exc: Exception) -> str:
    """Turn any tool failure into a message the agent can act on."""
    if isinstance(exc, ToolException):
        return f"Tool error: {exc}"
    log.exception("unexpected tool failure", exc_info=exc)
    return (f"Tool error: unexpected {type(exc).__name__}. "
            "Don't retry this tool with the same input; try another approach or explain the limitation.")


# --------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------- #
def build_graph(
    llm: LLMProvider,
    tools: Sequence[BaseTool],
    known_tickers: Sequence[str],
    settings: Settings,
    checkpointer=None,
):
    planner = llm.build(schema=Plan)
    agent_llm = llm.build(tools=tools)
    # Models sometimes answer from memory, so the first step on a filings question must be a search.
    search_first_llm = llm.build(tools=tools, tool_choice="search_filings")
    verifier = llm.build(schema=Verdict) if settings.verify_answers else None
    tickers_text = ", ".join(known_tickers)

    def guard(state: AgentState) -> dict:
        try:
            check_input(state["question"], settings.max_question_chars)
        except AnalystError as exc:
            return {"error": exc.to_dict()}
        return {"verify_attempts": 0, "verdict": None, "error": None}

    def plan(state: AgentState) -> dict:
        q = state["question"]
        try:
            p: Plan = planner.invoke([SystemMessage(prompts.PLANNER.format(tickers=tickers_text)), HumanMessage(q)])
            p.tickers = [t.upper() for t in p.tickers if t.upper() in known_tickers]
            if not p.sub_questions:
                p.sub_questions = [q]
        except Exception as exc:
            log.warning("planner failed, using heuristic plan: %s", exc)
            p = heuristic_plan(q, known_tickers)
        log.info("plan: %s", p.model_dump())
        return {"plan": p.model_dump()}

    def refuse(state: AgentState) -> dict:
        return {"messages": [AIMessage(
            "I can only help with questions about companies, their annual reports, financial "
            "metrics and stock prices. Try e.g. *What were NVIDIA's main risk factors in 2023?*")]}

    def agent(state: AgentState) -> dict:
        p = state.get("plan") or {}
        system = SystemMessage(prompts.AGENT.format(
            intent=p.get("intent", "filings"),
            tickers=", ".join(p.get("tickers", [])) or "not identified",
            sub_questions=json.dumps(p.get("sub_questions", []))))
        searched = any(isinstance(m, ToolMessage) for m in current_turn(state["messages"]))
        model = search_first_llm if needs_filings(state) and not searched else agent_llm
        try:
            ai = model.invoke([system, *state["messages"]])
        except Exception as exc:
            err = classify_llm_exception(exc)
            log.error("agent LLM call failed: %s (%s)", err.code, err.detail)
            return {"error": err.to_dict()}
        return {"messages": [ai]}

    def verify(state: AgentState) -> dict:
        turn = current_turn(state["messages"])
        answer = turn[-1].content if turn and isinstance(turn[-1], AIMessage) else ""
        sources = "\n\n".join(str(m.content) for m in turn if isinstance(m, ToolMessage))
        attempts = state.get("verify_attempts", 0)

        def revise(issues: List[str]) -> dict:
            log.info("answer not supported, asking for revision: %s", issues)
            feedback = HumanMessage(prompts.VERIFY_FEEDBACK.format(issues="; ".join(issues)), name=FACT_CHECKER)
            return {"messages": [feedback], "verify_attempts": attempts + 1,
                    "verdict": {"supported": False, "issues": issues}}

        # Checks that need no LLM: are the cited passages real, and are there any?
        ids = set(cited_ids(str(answer)))
        made_up = sorted(i for i in ids if f"[{i}]" not in sources)
        if made_up:
            issues = [f"cited passages that no search returned: {', '.join(made_up)}"]
            return revise(issues) if attempts < 1 else {"verdict": {"supported": False, "issues": issues}}
        if not ids and needs_filings(state) and attempts < 1:
            return revise(["no passage id is cited. Cite the passages you used, or say what the filings don't contain"])
        if not sources:
            # Nothing to check against (e.g. a clarifying reply).
            return {"verdict": {"supported": None, "issues": ["no sources used"]}}
        try:
            v: Verdict = verifier.invoke(prompts.VERIFIER.format(
                question=state["question"], sources=sources[:12000], answer=answer))
        except Exception as exc:
            log.warning("verifier failed, skipping check: %s", exc)
            return {"verdict": {"supported": None, "issues": ["verification unavailable"]}}
        if not v.supported and attempts < 1:
            return revise(v.issues)
        return {"verdict": v.model_dump()}

    def error(state: AgentState) -> dict:
        return {"messages": [AIMessage(state["error"]["message"], additional_kwargs={"error": state["error"]})]}

    # Routing --------------------------------------------------------------
    def after_guard(state: AgentState) -> str:
        return "error" if state.get("error") else "plan"

    def after_plan(state: AgentState) -> str:
        return "refuse" if (state.get("plan") or {}).get("intent") == "out_of_scope" else "agent"

    def after_agent(state: AgentState) -> str:
        if state.get("error"):
            return "error"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "verify" if verifier is not None else END

    def after_verify(state: AgentState) -> str:
        last = state["messages"][-1]
        return "agent" if isinstance(last, HumanMessage) and last.name == FACT_CHECKER else END

    g = StateGraph(AgentState)
    g.add_node("guard", guard)
    g.add_node("plan", plan)
    g.add_node("refuse", refuse)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=tool_error_handler))
    g.add_node("verify", verify)
    g.add_node("error", error)

    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, ["plan", "error"])
    g.add_conditional_edges("plan", after_plan, ["agent", "refuse"])
    g.add_conditional_edges("agent", after_agent, ["tools", "verify", "error", END])
    g.add_edge("tools", "agent")
    g.add_conditional_edges("verify", after_verify, ["agent", END])
    g.add_edge("refuse", END)
    g.add_edge("error", END)
    return g.compile(checkpointer=checkpointer)
