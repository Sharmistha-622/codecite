"""Hybrid retrieval: BM25 over code-aware tokens, plus optional vector search,
fused with Reciprocal Rank Fusion (RRF).

BM25 alone is surprisingly strong on code because identifiers carry meaning;
vectors help when the question uses different words than the code does.
"""
from __future__ import annotations

import os
import re

import numpy as np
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

# Embedding model for vector search. bge-small is small (~130 MB) and runs fine on a laptop CPU.
EMBED_MODEL = os.getenv("CODECITE_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# bge models are trained to put this instruction in front of a search query (not the documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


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
        self.model = None      # the embedding model
        self.vectors = None    # one embedding per chunk: shape (number of chunks, 384)
        if use_vector is None:
            use_vector = os.getenv("CODECITE_VECTOR", "1") == "1"
        if use_vector:
            self._init_vector()

    def _init_vector(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("[codecite] sentence-transformers not installed: vector search off")
            return
        self.model = SentenceTransformer(EMBED_MODEL)

        # Embedding 1,000+ chunks takes a minute, so save the result and reuse it next time.
        cache_dir = os.path.join(self.repo, ".codecite_index")
        cache = os.path.join(cache_dir, f"{EMBED_MODEL.replace('/', '_')}_{len(self.chunks)}.npy")
        if os.path.exists(cache):
            self.vectors = np.load(cache)
            return
        texts = [f"{c.header()}\n{c.text}"[:2000] for c in self.chunks]
        self.vectors = self.model.encode(texts, normalize_embeddings=True,
                                         batch_size=32, show_progress_bar=True)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache, self.vectors)

    def search(self, query: str, k: int = 8) -> list[Chunk]:
        by_id = {c.id: c for c in self.chunks}

        # 1) keyword ranking (BM25), with tests/ and docs/ pushed down
        scores = self.bm25.get_scores(tokenize(query))
        for i, c in enumerate(self.chunks):
            if c.path.startswith(LOW_PRIORITY_DIRS):
                scores[i] *= LOW_PRIORITY_WEIGHT
        bm25_rank = [self.chunks[i].id for i in np.argsort(-scores)[:50]]
        rankings = [bm25_rank]

        # 2) meaning ranking (vectors): cosine similarity between question and every chunk.
        #    Vectors are normalized to length 1, so a dot product IS the cosine similarity.
        if self.vectors is not None:
            q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
            sims = self.vectors @ q
            rankings.append([self.chunks[i].id for i in np.argsort(-sims)[:50]])

        # 3) Reciprocal Rank Fusion: each list votes 1/(60 + position) for its chunks.
        #    Uses positions, not raw scores, so BM25 and cosine never need to be on the same scale.
        fused: dict[str, float] = {}
        for ranking in rankings:
            for r, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + r)
        top = sorted(fused, key=lambda c: -fused[c])[:k]
        return [by_id[c] for c in top]
