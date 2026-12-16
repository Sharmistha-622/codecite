"""FastAPI server.  Run:  CODECITE_REPO=/path/to/repo uvicorn api:app --reload"""
import os

from fastapi import FastAPI
from pydantic import BaseModel

from codecite.agent import ask, build
from codecite.retrieve import Retriever

app = FastAPI(title="CodeCite", description="Ask questions about a codebase; get answers with verified file:line citations.")
_retriever = Retriever(os.environ.get("CODECITE_REPO", "."))
_agent = build(_retriever)


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"repo": _retriever.repo, "chunks": len(_retriever.chunks),
            "vector": _retriever.collection is not None}


@app.post("/ask")
def ask_endpoint(q: Question):
    s = ask(_agent, q.question)
    return {"answer": s["answer"], "citations": s.get("citations", []), "trace": s["trace"]}
