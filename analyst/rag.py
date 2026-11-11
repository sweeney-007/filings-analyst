"""Corrective RAG pipeline used by the `search_filings` tool.

    query + company filter
          │
          ▼
    hybrid search (BM25 + vectors, RRF) ──► LLM relevance grading
                                                  │
                    relevant passages found? ─────┤
                       yes ▼                      │ no (and retries left)
               return passages with ids           ▼
                                      LLM rewrites the query in 10-K
                                      vocabulary, search again (multi-query)

Grading and rewriting can be switched off (RAG_GRADE=false) to save LLM
calls, e.g. on a free tier with tight rate limits.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from . import prompts
from .config import Settings
from .llm import LLMProvider
from .log import get_logger
from .retrieval import KnowledgeBase

log = get_logger(__name__)


class Relevant(BaseModel):
    relevant_ids: List[str] = Field(description="ids of passages relevant to the question")


class Rewrites(BaseModel):
    queries: List[str] = Field(description="up to 3 alternative search queries", max_length=3)


@dataclass
class RagResult:
    passages: List[Document]
    queries: List[str]
    rewrites_used: int = 0
    graded: bool = False
    notes: List[str] = field(default_factory=list)


def format_passages(docs: Sequence[Document]) -> str:
    return "\n".join(f"[{d.metadata['id']}] ({d.metadata['source']}) {d.page_content}" for d in docs)


class CorrectiveRAG:
    def __init__(self, kb: KnowledgeBase, llm: Optional[LLMProvider], settings: Settings):
        self.kb = kb
        self.s = settings
        self._grader = llm.build(schema=Relevant) if (llm and settings.rag_grade) else None
        self._rewriter = llm.build(schema=Rewrites) if (llm and settings.rag_grade) else None

    def _grade(self, question: str, docs: List[Document]) -> List[Document]:
        if not self._grader or not docs:
            return docs
        try:
            out: Relevant = self._grader.invoke(
                prompts.GRADER.format(question=question, passages=format_passages(docs)))
        except Exception as exc:
            # Grading is an optimization: if it fails, keep the passages
            # rather than failing the whole question.
            log.warning("grading failed, keeping ungraded passages: %s", exc)
            return docs
        keep = set(out.relevant_ids)
        return [d for d in docs if d.metadata["id"] in keep]

    def _rewrite(self, question: str, tickers: Sequence[str]) -> List[str]:
        try:
            out: Rewrites = self._rewriter.invoke(
                prompts.REWRITER.format(question=question, tickers=", ".join(tickers) or "all companies"))
            return [q for q in out.queries if q.strip()][:3]
        except Exception as exc:
            log.warning("query rewrite failed: %s", exc)
            return []

    def run(self, question: str, tickers: Optional[Sequence[str]] = None) -> RagResult:
        queries = [question]
        result = RagResult(passages=[], queries=list(queries))
        for attempt in range(self.s.rag_max_rewrites + 1):
            docs = self.kb.search(queries, k=self.s.final_k, tickers=tickers, candidates=self.s.retrieve_k)
            graded = self._grade(question, docs)
            result.graded = self._grader is not None
            if graded:
                result.passages = graded
                return result
            if attempt < self.s.rag_max_rewrites and self._rewriter is not None:
                new = self._rewrite(question, tickers or [])
                if not new:
                    break
                queries = [question, *new]
                result.queries.extend(new)
                result.rewrites_used += 1
                log.info("no relevant passages; retrying with rewrites: %s", new)
        result.notes.append("No relevant passages found in the 10-K knowledge base.")
        return result
