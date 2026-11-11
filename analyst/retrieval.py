"""Hybrid retrieval: keyword search (BM25) + vector search (Qdrant), fused with RRF.

Why hybrid? Financial questions mix exact terms (tickers, "Form 10-K",
"goodwill impairment", specific numbers) where keyword search is strong, with
paraphrases ("how much did they spend on research") where embeddings are
strong. Reciprocal Rank Fusion combines the two rankings without having to
calibrate their very different score scales.
"""

import json
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from .errors import RetrievalError
from .log import get_logger

log = get_logger(__name__)

_STOP = set(
    "a an and are as at be by did do does for from has have how in is it its of on or "
    "that the their this to was were what when where which who why will with".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[.'][a-z0-9]+)*", text.lower()) if t not in _STOP]


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Combine ranked id lists: score = sum over lists of 1 / (k + rank).

    k=60 comes from the original RRF paper (Cormack et al., 2009). It stops
    the very top ranks of any single list from dominating.
    """
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def load_corpus(path: str) -> List[Document]:
    docs = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            text = d.pop("text")
            docs.append(Document(page_content=text, metadata=d))
    return docs


class KnowledgeBase:
    """Holds the passages and both search indexes."""

    def __init__(
        self,
        docs: List[Document],
        embeddings: Embeddings,
        collection: str = "filings",
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
    ):
        from langchain_qdrant import QdrantVectorStore

        self.docs = docs
        self.by_id: Dict[str, Document] = {d.metadata["id"]: d for d in docs}
        self.tickers = sorted({d.metadata["ticker"] for d in docs})

        # Keyword index.
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])
        self._ticker_arr = np.array([d.metadata["ticker"] for d in docs])

        # Vector index: in memory by default, or a Qdrant server/cloud.
        try:
            if qdrant_url:
                from qdrant_client import QdrantClient

                client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
                if client.collection_exists(collection):
                    self._vs = QdrantVectorStore(client=client, collection_name=collection, embedding=embeddings)
                else:
                    self._vs = QdrantVectorStore.from_documents(
                        docs, embeddings, url=qdrant_url, api_key=qdrant_api_key, collection_name=collection)
            else:
                self._vs = QdrantVectorStore.from_documents(
                    docs, embeddings, location=":memory:", collection_name=collection)
        except Exception as exc:  # network, auth, schema problems
            raise RetrievalError(f"could not build vector index: {exc}") from exc
        log.info("knowledge base ready: %d passages, %d companies", len(docs), len(self.tickers))

    # ------------------------------------------------------------------ #
    def _ticker_filter(self, tickers: Optional[Sequence[str]]):
        if not tickers:
            return None
        from qdrant_client import models

        return models.Filter(must=[models.FieldCondition(
            key="metadata.ticker", match=models.MatchAny(any=list(tickers)))])

    def keyword_search(self, query: str, k: int, tickers: Optional[Sequence[str]] = None) -> List[str]:
        scores = self._bm25.get_scores(tokenize(query))
        if tickers:
            scores = np.where(np.isin(self._ticker_arr, list(tickers)), scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [self.docs[i].metadata["id"] for i in top if np.isfinite(scores[i]) and scores[i] > 0]

    def vector_search(self, query: str, k: int, tickers: Optional[Sequence[str]] = None) -> List[str]:
        try:
            hits = self._vs.similarity_search(query, k=k, filter=self._ticker_filter(tickers))
        except Exception as exc:
            raise RetrievalError(f"vector search failed: {exc}") from exc
        return [h.metadata["id"] for h in hits]

    def search(
        self,
        queries: Sequence[str],
        k: int = 5,
        tickers: Optional[Sequence[str]] = None,
        candidates: int = 8,
        mode: str = "hybrid",
    ) -> List[Document]:
        """Run every query through the chosen retriever(s), fuse, return the top k passages."""
        tickers = [t for t in (tickers or []) if t in self.tickers] or None
        rankings = []
        for q in queries:
            if mode in ("hybrid", "keyword"):
                rankings.append(self.keyword_search(q, candidates, tickers))
            if mode in ("hybrid", "vector"):
                rankings.append(self.vector_search(q, candidates, tickers))
        fused = reciprocal_rank_fusion(rankings)[:k]
        out = []
        for doc_id, score in fused:
            d = self.by_id[doc_id]
            out.append(Document(page_content=d.page_content, metadata={**d.metadata, "score": round(score, 4)}))
        return out
