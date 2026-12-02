"""Hybrid policy index: BM25 keyword search plus vector search, merged by rank fusion.

Keywords find clause numbers, amounts and exact terms; vectors find paraphrases. With a few
dozen clauses an exact dot product over all vectors is instant, so no vector database is used.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from audit_copilot.rag.chunking import Chunk, chunk_folder
from audit_copilot.rag.embeddings import Embedder, TfidfEmbedder

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,\-][a-z0-9]+)*")
RRF_K = 60


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def default_policy_dir() -> Path:
    """``AUDIT_POLICY_DIR``, else ``./policies``, else the repository's ``policies/``."""
    if env := os.environ.get("AUDIT_POLICY_DIR"):
        return Path(env)
    cwd = Path.cwd() / "policies"
    if cwd.is_dir():
        return cwd
    return Path(__file__).resolve().parents[3] / "policies"


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    bm25_rank: int
    vector_rank: int


class PolicyIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        if not chunks:
            raise ValueError("no policy clauses to index")
        self.chunks = chunks
        self.by_id = {c.clause_id: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])
        self.embedder = embedder or TfidfEmbedder()
        self.vectors = self.embedder.embed_documents([c.search_text for c in chunks])

    @classmethod
    def from_folder(
        cls, folder: str | Path | None = None, embedder: Embedder | None = None
    ) -> PolicyIndex:
        return cls(chunk_folder(folder or default_policy_dir()), embedder)

    def has(self, clause_id: str) -> bool:
        return clause_id in self.by_id

    def get(self, clause_id: str) -> Chunk | None:
        return self.by_id.get(clause_id)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        bm = self.bm25.get_scores(tokenize(query))
        vec = self.vectors @ self.embedder.embed_query(query)
        bm_rank = np.empty(len(bm), dtype=int)
        bm_rank[np.argsort(-bm, kind="stable")] = np.arange(1, len(bm) + 1)
        vec_rank = np.empty(len(vec), dtype=int)
        vec_rank[np.argsort(-vec, kind="stable")] = np.arange(1, len(vec) + 1)
        fused = 1.0 / (RRF_K + bm_rank) + 1.0 / (RRF_K + vec_rank)
        order = np.argsort(-fused, kind="stable")[:k]
        return [
            SearchHit(self.chunks[i], float(fused[i]), int(bm_rank[i]), int(vec_rank[i]))
            for i in order
        ]
