"""Evaluate CodeCite (and any other code assistant) on questions with known answers.

Each question has one or more gold (file, line) locations. An answer counts as
grounded when it cites a range that contains a gold line.

  retrieval  - no LLM needed. hit@1, hit@5, MRR of the retriever.
  agent      - runs the full CRAG agent; grounded rate + share of citations
               that were actually in the evidence the model saw.
  external   - scores answers you collected from another tool (e.g. Code0 Chat),
               from a JSONL of {"id": ..., "answer": "..."}.

  python evals/run_eval.py retrieval --repo ../requests
  python evals/run_eval.py agent     --repo ../requests
  python evals/run_eval.py external  --answers evals/code0_answers.jsonl
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from codecite import citations as cit  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def chunk_hits(chunk, gold):
    return any(cit._same_file(g[0], chunk.path) and chunk.start <= g[1] <= chunk.end for g in gold)


def run_retrieval(qs, repo, vector):
    from codecite.retrieve import Retriever
    r = Retriever(repo, use_vector=vector)
    print(f"indexed {len(r.chunks)} chunks | vector search: {'on' if r.vectors is not None else 'off'}\n")
    h1 = h5 = mrr = 0.0
    for q in qs:
        res = r.search(q["question"], k=10)
        rank = next((i + 1 for i, c in enumerate(res) if chunk_hits(c, q["gold"])), None)
        h1 += rank == 1
        h5 += bool(rank and rank <= 5)
        mrr += 1 / rank if rank else 0
        top = res[0].header() if res else "-"
        print(f"{q['id']}  rank={rank or '>10':>4}  top: {top}")
    n = len(qs)
    print(f"\nhit@1 {h1/n:.0%}   hit@5 {h5/n:.0%}   MRR {mrr/n:.2f}   (n={n})")


_trees: dict = {}


def gold_span(repo, path, line):
    """Widen a gold line to the whole function/method/class that contains it.

    A gold label like utils.py:204 marks where get_netrc_auth starts. A precise
    citation such as utils.py:228-232 (inside that function) is just as correct,
    so it should count. Lines outside any def (module constants) stay a single line.
    """
    full = os.path.join(repo, path)
    if not path.endswith(".py") or not os.path.exists(full):
        return line, line
    if full not in _trees:
        with open(full, encoding="utf-8") as f:
            _trees[full] = ast.parse(f.read())
    best = None
    for node in ast.walk(_trees[full]):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if start <= line <= node.end_lineno and (best is None or node.end_lineno - start < best[1] - best[0]):
                best = (start, node.end_lineno)
    return best or (line, line)


def hits_gold(citations, gold, repo, strict):
    for path, line in gold:
        start, end = (line, line) if strict else gold_span(repo, path, line)
        if any(cit._same_file(c.path, path) and c.start <= end and c.end >= start for c in citations):
            return True
    return False


def score_answers(qs, answers, evidence_by_id=None, repo=None, strict=False):
    grounded = total_c = supported_c = 0
    rows = []
    for q in qs:
        a = answers.get(q["id"], "")
        cs = cit.parse(a)
        ok = hits_gold(cs, q["gold"], repo, strict)
        grounded += ok
        if evidence_by_id is not None:
            cs = cit.verify(cs, evidence_by_id.get(q["id"], []))
            total_c += len(cs)
            supported_c += sum(c.supported for c in cs)
        rows.append((q["id"], ok, len(cs)))
    for qid, ok, nc in rows:
        print(f"{qid}  {'grounded' if ok else 'MISSED  '}  citations={nc}")
    print(f"\ngrounded answers: {grounded}/{len(qs)} ({grounded/len(qs):.0%})")
    if evidence_by_id is not None and total_c:
        print(f"citations backed by retrieved evidence: {supported_c}/{total_c} ({supported_c/total_c:.0%})")


def run_agent(qs, repo, vector):
    from codecite.agent import ask, build
    from codecite.retrieve import Retriever
    app = build(Retriever(repo, use_vector=vector))
    answers, evidence, out = {}, {}, []
    for q in qs:
        t = time.time()
        s = ask(app, q["question"])
        answers[q["id"]] = s["answer"]
        evidence[q["id"]] = s.get("evidence", [])
        out.append({"id": q["id"], "answer": s["answer"], "trace": s["trace"],
                    "seconds": round(time.time() - t, 1)})
        print(f"{q['id']} done in {out[-1]['seconds']}s")
    with open(os.path.join(HERE, "codecite_answers.jsonl"), "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print()
    score_answers(qs, answers, evidence, repo=repo)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["retrieval", "agent", "external"])
    p.add_argument("--repo", default=os.path.join(HERE, "..", "..", "requests"))
    p.add_argument("--questions", default=os.path.join(HERE, "requests_v2.32.3.jsonl"))
    p.add_argument("--answers", help="JSONL of {id, answer} for external mode")
    p.add_argument("--no-vector", action="store_true", help="BM25 only")
    p.add_argument("--strict", action="store_true",
                   help="old scoring: a citation must contain the exact gold line")
    a = p.parse_args()
    qs = load(a.questions)
    if a.mode == "retrieval":
        run_retrieval(qs, a.repo, not a.no_vector)
    elif a.mode == "agent":
        run_agent(qs, a.repo, not a.no_vector)
    else:
        if not a.answers:
            sys.exit("--answers is required for external mode")
        print(f"scoring: {'strict (exact gold line)' if a.strict else 'gold line widened to its enclosing function'}\n")
        score_answers(qs, {r["id"]: r["answer"] for r in load(a.answers)}, repo=a.repo, strict=a.strict)
