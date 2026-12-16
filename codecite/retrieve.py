"""Hybrid retrieval: BM25 over code-aware tokens, plus optional vector search,
fused with Reciprocal Rank Fusion (RRF).

BM25 alone is surprisingly strong on code because identifiers carry meaning;
vectors help when the question uses different words than the code does.
"""
from __future__ import annotations

import os
import re

from rank_bm25 import BM25Okapi

from .ingest import Chunk, chunk_repo

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WORD = re.compile(r"[A-Za-z0-9]+")
# Tests and docs describe code in plain English, so they often beat the real
# source code on keyword match. Their scores are multiplied by this weight.
LOW_PRIORITY_DIRS = ("tests/", "docs/")
LOW_PRIORITY_WEIGHT = float(os.getenv("CODECITE_LOW_PRIORITY_WEIGHT", "0.4"))
STOP = {"the", "a", "an", "of", "to", "in", "is", "it", "and", "or", "for", "on", "how",
        "does", "do", "what", "where", "which", "when", "this", "that", "with", "be",
        "self", "return", "if", "else", "none", "true", "false", "def", "import", "from"}


def tokenize(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text):
        parts = _CAMEL.sub(" ", w).lower().split()
        for p in parts + ([w.lower()] if len(parts) > 1 else []):
            if p not in STOP and len(p) > 1:
                out.append(p)
    return out


class Retriever:
    def __init__(self, repo: str, use_vector: bool | None = None):
        self.repo = os.path.abspath(repo)
        self.chunks: list[Chunk] = chunk_repo(self.repo)
        # symbol + path are repeated in the indexed text so names weigh more
        docs = [tokenize(f"{c.symbol} {c.symbol} {c.path} {c.text}") for c in self.chunks]
        self.bm25 = BM25Okapi(docs)
        self.collection = None
        if use_vector is None:
            use_vector = os.getenv("CODECITE_VECTOR", "1") == "1"
        if use_vector:
            self._init_vector()

    def _init_vector(self) -> None:
        try:
            import chromadb
        except ImportError:
            return
        try:
            path = os.path.join(self.repo, ".codecite_index")
            client = chromadb.PersistentClient(path=path)
            col = client.get_or_create_collection("chunks")
            if col.count() != len(self.chunks):
                client.delete_collection("chunks")
                col = client.get_or_create_collection("chunks")
                for i in range(0, len(self.chunks), 200):
                    batch = self.chunks[i:i + 200]
                    col.add(ids=[c.id for c in batch],
                            documents=[f"{c.header()}\n{c.text}" for c in batch])
            self.collection = col
        except Exception as e:  # embedding model download can fail offline
            print(f"[codecite] vector search disabled: {e}")
            self.collection = None

    def search(self, query: str, k: int = 8) -> list[Chunk]:
        by_id = {c.id: c for c in self.chunks}
        scores = self.bm25.get_scores(tokenize(query))
        for i, c in enumerate(self.chunks):
            if c.path.startswith(LOW_PRIORITY_DIRS):
                scores[i] *= LOW_PRIORITY_WEIGHT
        bm25_rank = [self.chunks[i].id for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:50]]
        rankings = [bm25_rank]
        if self.collection is not None:
            res = self.collection.query(query_texts=[query], n_results=50)
            rankings.append(res["ids"][0])
        fused: dict[str, float] = {}
        for ranking in rankings:
            for r, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + r)
        top = sorted(fused, key=lambda c: -fused[c])[:k]
        return [by_id[c] for c in top]
