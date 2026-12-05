"""Hybrid-ready lexical retrieval. BM25 over the bundled corpus.

Corrective search rewrites the query and searches this corpus again.
It does not fetch a URL from the question.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

CORPUS = Path(__file__).resolve().parent / "corpus"
_STOP = {
    "a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "with", "from",
    "by", "is", "are", "was", "were", "be", "this", "that", "these", "those",
    "what", "which", "who", "how", "when", "where", "why", "do", "does", "did",
    "can", "could", "should", "would", "please", "give", "me", "about", "into",
    "at", "it", "its", "as", "if", "than", "then", "two", "both",
}


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return [w for w in words if w not in _STOP and len(w) > 1]


@lru_cache(maxsize=1)
def _index() -> tuple[BM25Okapi, tuple[dict, ...]]:
    docs = []
    for path in sorted(CORPUS.glob("*.md")):
        docs.append({"id": path.stem, "title": path.stem, "text": path.read_text()})
    tokenized = [tokenize(doc["text"]) for doc in docs]
    return BM25Okapi(tokenized), tuple(docs)


def search(query: str, k: int = 4) -> dict:
    engine, docs = _index()
    tokens = tokenize(query)
    if not tokens:
        return {"chunks": [], "relevance": 0.0, "query": query}
    scores = list(engine.get_scores(tokens))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    top = float(scores[order[0]]) if order else 0.0
    # Squash BM25 into a 0–1 relevance the controller can threshold.
    relevance = top / (top + 2.5) if top > 0 else 0.0
    chunks = []
    for i in order:
        if scores[i] <= 0:
            continue
        chunks.append({
            "id": docs[i]["id"],
            "score": float(scores[i]),
            "text": docs[i]["text"],
        })
    return {"chunks": chunks, "relevance": float(relevance), "query": query}


def rewrite(query: str) -> str:
    kept = tokenize(query)
    extra = []
    low = query.lower()
    if any(w in low for w in ("refund", "return", "digital", "restock", "policy")):
        extra += ["refund", "window", "digital", "restocking"]
    if any(w in low for w in ("medicine", "drug", "together", "leaflet", "thinner", "painkiller")):
        extra += ["do", "not", "take", "together", "bleeding", "leaflet"]
    if any(w in low for w in ("price", "plank", "hinge", "catalog", "cost")):
        extra += ["price", "list", "plank", "hinge"]
    return " ".join(kept + extra)
