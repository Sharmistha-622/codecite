"""Corrective RAG (CRAG) agent over a codebase, built with LangGraph.

    retrieve -> grade -> (enough evidence?) -> generate -> verify_citations
                  |                               ^
                  +-- no --> rewrite_query -------+ (up to MAX_RETRIES, then answer honestly)

The grader throws away chunks that don't help; if nothing useful is left, the
agent rewrites the question in the vocabulary of the code and searches again.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import citations as cit
from .ingest import Chunk
from .llm import chat, chat_json
from .retrieve import Retriever

MAX_RETRIES = 2
K = 8


class State(TypedDict, total=False):
    question: str
    query: str
    attempts: int
    candidates: list[Chunk]
    evidence: list[Chunk]
    trace: list[str]
    answer: str
    citations: list[dict]


def _fmt(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] {c.header()}\n```\n{c.text.rstrip()}\n```" for i, c in enumerate(chunks))


def build(retriever: Retriever):
    def retrieve(s: State) -> State:
        q = s.get("query") or s["question"]
        found = retriever.search(q, k=K)
        # keep evidence from earlier rounds; add new chunks after it
        seen = {c.id for c in s.get("evidence", [])}
        cands = [c for c in found if c.id not in seen]
        return {"candidates": cands, "trace": s.get("trace", []) + [f"retrieve: {q!r} -> {len(cands)} chunks"]}

    def grade(s: State) -> State:
        cands = s["candidates"]
        if not cands:
            return {"trace": s["trace"] + ["grade: nothing new"]}
        verdict = chat_json(
            "You judge whether code snippets help answer a developer's question about a codebase.",
            f"Question: {s['question']}\n\nSnippets:\n{_fmt(cands)}\n\n"
            'Return {"relevant": [indices of snippets that directly help answer]}.',
        )
        keep = {i for i in verdict.get("relevant", []) if isinstance(i, int) and 0 <= i < len(cands)}
        kept = [c for i, c in enumerate(cands) if i in keep]
        return {"evidence": s.get("evidence", []) + kept,
                "trace": s["trace"] + [f"grade: kept {len(kept)}/{len(cands)}"]}

    def route(s: State) -> str:
        if s.get("evidence"):
            return "generate"
        return "rewrite" if s.get("attempts", 0) < MAX_RETRIES else "generate"

    def rewrite(s: State) -> State:
        out = chat_json(
            "You rewrite developer questions into search queries for a code search engine. "
            "Use likely identifiers: function names, class names, config keys, file names.",
            f"Question: {s['question']}\nPrevious query: {s.get('query') or s['question']}\n"
            'Return {"query": "..."} using different words from the previous query.',
        )
        q = out.get("query") or s["question"]
        return {"query": q, "attempts": s.get("attempts", 0) + 1,
                "trace": s["trace"] + [f"rewrite -> {q!r}"]}

    def generate(s: State) -> State:
        ev = s.get("evidence", [])
        if not ev:
            return {"answer": "I couldn't find code in this repository that answers that. "
                              "Try naming a function, file or error message.",
                    "trace": s["trace"] + ["generate: no evidence, declined"]}
        ans = chat(
            "You answer questions about a codebase using ONLY the snippets given. "
            "After every claim, cite the snippet as [path:start-end] using the exact path and "
            "line range shown in its header (you may narrow the range). "
            "If the snippets don't fully answer the question, say what is missing. Be concise.",
            f"Question: {s['question']}\n\nSnippets:\n{_fmt(ev)}",
        )
        return {"answer": ans, "trace": s["trace"] + ["generate"]}

    def verify(s: State) -> State:
        cs = cit.verify(cit.parse(s.get("answer", "")), s.get("evidence", []))
        bad = [c for c in cs if not c.supported]
        ans = s.get("answer", "")
        if bad:
            ans += "\n\n⚠️ Unverified citations (not in retrieved evidence): " + \
                   ", ".join(f"{c.path}:{c.start}-{c.end}" for c in bad)
        return {"answer": ans, "citations": [c.__dict__ for c in cs],
                "trace": s["trace"] + [f"verify: {len(cs) - len(bad)}/{len(cs)} citations supported"]}

    g = StateGraph(State)
    for name, fn in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                     ("generate", generate), ("verify", verify)]:
        g.add_node(name, fn)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, {"rewrite": "rewrite", "generate": "generate"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "verify")
    g.add_edge("verify", END)
    return g.compile()


def ask(app, question: str) -> State:
    return app.invoke({"question": question, "attempts": 0, "trace": [], "evidence": []})
