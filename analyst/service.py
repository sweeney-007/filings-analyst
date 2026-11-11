"""The application service: builds everything once and answers questions.

Used by both the API and the Streamlit UI, so they behave the same.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from .config import Settings, get_settings
from .embeddings import Model2VecEmbeddings
from .errors import AgentLoopError, AnalystError, classify_llm_exception
from .graph import build_graph, current_turn
from .llm import LLMProvider
from .log import get_logger, request_id_var
from .rag import CorrectiveRAG
from .retrieval import KnowledgeBase, load_corpus
from .tools import make_tools

log = get_logger(__name__)


@dataclass
class Answer:
    answer: str
    citations: List[Dict[str, Any]]
    steps: List[Dict[str, Any]]
    plan: Optional[Dict[str, Any]]
    verdict: Optional[Dict[str, Any]]
    error: Optional[Dict[str, Any]]
    thread_id: str
    request_id: str
    latency_ms: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def summarize_turn(messages) -> tuple:
    """Pull the final answer, tool steps and cited passages out of one turn."""
    turn = current_turn(messages)
    steps, citations = [], {}
    for m in turn:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                steps.append({"type": "tool_call", "tool": tc["name"], "args": tc["args"]})
        elif isinstance(m, ToolMessage):
            steps.append({"type": "tool_result", "tool": m.name, "status": m.status,
                          "preview": str(m.content)[:300]})
            for p in (m.artifact or []) if isinstance(m.artifact, list) else []:
                citations[p["id"]] = p
    final = turn[-1] if turn and isinstance(turn[-1], AIMessage) else None
    answer = final.content if final else ""
    if isinstance(answer, list):  # some providers return content blocks
        answer = "".join(b.get("text", "") for b in answer if isinstance(b, dict))
    cited = [c for cid, c in citations.items() if cid in answer] or list(citations.values())
    return answer, steps, cited


class AnalystService:
    def __init__(self, settings: Optional[Settings] = None, llm: Optional[LLMProvider] = None,
                 kb: Optional[KnowledgeBase] = None, http=None):
        self.settings = settings or get_settings()
        t0 = time.time()
        self.kb = kb or KnowledgeBase(
            load_corpus(self.settings.corpus_path), Model2VecEmbeddings(self.settings.embed_model),
            collection=self.settings.qdrant_collection, qdrant_url=self.settings.qdrant_url,
            qdrant_api_key=self.settings.qdrant_api_key)
        self.llm = llm or LLMProvider(self.settings)
        self.rag = CorrectiveRAG(self.kb, self.llm, self.settings)
        self.tools = make_tools(self.rag, self.settings, http=http)
        self.graph = build_graph(self.llm, self.tools, self.kb.tickers, self.settings, checkpointer=InMemorySaver())
        log.info("service ready in %.1fs (model %s)", time.time() - t0, self.settings.llm_model)

    def _config(self, thread_id: str) -> dict:
        # Each graph step counts towards the limit; ~3 steps per tool round trip.
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.settings.agent_max_steps * 3}

    @staticmethod
    def _inputs(question: str) -> dict:
        return {"messages": [HumanMessage(question)], "question": question}

    def ask(self, question: str, thread_id: Optional[str] = None) -> Answer:
        thread_id = thread_id or uuid.uuid4().hex
        rid = request_id_var.get() if request_id_var.get() != "-" else uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        t0 = time.time()
        try:
            state = self.graph.invoke(self._inputs(question), self._config(thread_id))
        except GraphRecursionError as exc:
            raise AgentLoopError(str(exc)) from exc
        except AnalystError:
            raise
        except Exception as exc:
            raise classify_llm_exception(exc) from exc
        finally:
            request_id_var.reset(token)
        answer, steps, cited = summarize_turn(state["messages"])
        latency = int((time.time() - t0) * 1000)
        log.info("answered in %d ms with %d steps", latency, len(steps))
        return Answer(answer=answer, citations=cited, steps=steps, plan=state.get("plan"),
                      verdict=state.get("verdict"), error=state.get("error"), thread_id=thread_id,
                      request_id=rid, latency_ms=latency)

    async def astream(self, question: str, thread_id: Optional[str] = None) -> AsyncIterator[dict]:
        """Yield events while the graph runs: node progress, answer tokens, final result."""
        thread_id = thread_id or uuid.uuid4().hex
        cfg = self._config(thread_id)
        t0 = time.time()
        try:
            async for mode, chunk in self.graph.astream(self._inputs(question), cfg, stream_mode=["updates", "messages"]):
                if mode == "messages":
                    msg, meta = chunk
                    if (isinstance(msg, AIMessageChunk) and meta.get("langgraph_node") == "agent"
                            and msg.content and not msg.tool_call_chunks):
                        yield {"type": "token", "text": msg.content if isinstance(msg.content, str) else ""}
                else:
                    for node, update in chunk.items():
                        event: Dict[str, Any] = {"type": "node", "node": node}
                        if node == "plan" and update:
                            event["plan"] = update.get("plan")
                        if node == "agent" and update and update.get("messages"):
                            calls = update["messages"][-1].tool_calls
                            event["tool_calls"] = [{"tool": c["name"], "args": c["args"]} for c in calls]
                        if node == "verify" and update:
                            event["verdict"] = update.get("verdict")
                        yield event
        except GraphRecursionError:
            yield {"type": "error", **AgentLoopError().to_dict()}
            return
        except Exception as exc:
            yield {"type": "error", **classify_llm_exception(exc).to_dict()}
            return
        state = (await self.graph.aget_state(cfg)).values
        answer, steps, cited = summarize_turn(state["messages"])
        yield {"type": "final", "answer": answer, "citations": cited, "steps": steps,
               "verdict": state.get("verdict"), "error": state.get("error"), "thread_id": thread_id,
               "latency_ms": int((time.time() - t0) * 1000)}
