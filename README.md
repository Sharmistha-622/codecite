# CodeCite

**Ask questions about a codebase. Get answers where every claim points to a
`file:line` — and every citation is checked.**

CodeCite is a corrective-RAG agent (LangGraph) over a Git repository, with an
evaluation harness that measures whether answers land on the right code. The
same harness can score any code assistant's answers, so it doubles as a small
benchmark for AI coding tools.

## Why

Code assistants are most dangerous when they're confidently wrong about *where*
something happens. CodeCite treats a citation as a claim to verify, not
decoration: if the model cites a line it was never shown, the answer says so.

## How it works

```
retrieve ──► grade ──► enough evidence? ──yes──► generate ──► verify citations
   ▲                        │
   └──── rewrite query ◄────no  (max 2 retries, then answer honestly)
```

| Stage | What it does |
|---|---|
| **Ingest** (`codecite/ingest.py`) | Python is split along the AST — one chunk per function, method and class header — so citations point at real symbols. Other files use overlapping line windows. |
| **Retrieve** (`codecite/retrieve.py`) | BM25 over code-aware tokens (`getAdapter` → `get`, `adapter`), optionally fused with ChromaDB vector search using Reciprocal Rank Fusion. |
| **Grade** | The LLM keeps only snippets that directly help. |
| **Rewrite** | If nothing survives, the question is rewritten in the code's vocabulary and searched again. |
| **Generate** | Answers only from kept evidence, citing `[path:start-end]`. |
| **Verify** (`codecite/citations.py`) | Every citation is checked against the evidence; unsupported ones are flagged in the answer. |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # add an OpenRouter (or any OpenAI-compatible) key

git clone --depth 1 --branch v2.32.3 https://github.com/psf/requests ../requests

python cli.py ../requests "Where is the Authorization header dropped on redirect?"
CODECITE_REPO=../requests uvicorn api:app --reload   # then POST /ask
```

## Evaluate

12 questions about `psf/requests` v2.32.3, each with verified gold `file:line`
locations (`evals/requests_v2.32.3.jsonl`).

```bash
python evals/run_eval.py retrieval --no-vector   # no API key needed
python evals/run_eval.py agent
python evals/run_eval.py external --answers evals/code0_answers.jsonl
```

### Results

| Retriever | hit@1 | hit@5 | MRR |
|---|---|---|---|
| BM25 baseline (12 questions) | 17% | 58% | 0.35 |
| + down-weight tests/ and docs/ | 46% | 69% | 0.58 |
| + hybrid: BM25 + bge-small vectors, RRF fusion | 62% | 77% | 0.70 |

| System | Grounded answers | Citations backed by evidence |
|---|---|---|
| CodeCite agent (gpt-4o-mini), first run | 6/13 (46%) | 10/10 (100%) |
| + citation-format fix and q06 label fix | 12/13 (92%) | 29/29 (100%) |

**Known failure: q07** ("where is an exception raised for 4xx/5xx?"). Retrieval ranks
`status_codes.py` above `Response.raise_for_status`, so the agent never sees the right code.
## Built with CodeZero AI IDE

Developed in VS Code with [CodeZero AI IDE](https://marketplace.visualstudio.com/items?itemName=frigga.code0).
`.claude/agents/rag-reviewer.md` is a reviewer agent for LLM/RAG changes.
I used Code0's Chat to answer the same 13 questions as CodeCite, then scored both with the same eval (results below).


## CodeCite vs Code0 (13 questions, requests v2.32.3)

| | CodeCite (gpt-4o-mini) | Code0 Chat (Claude Opus) |
|---|---|---|
| Automatic score | 12/13 (92%) | 11/13 (85%) |
| Hand-checked score | 12/13 | 13/13 |
| Time per answer | ~5 s | ~10-15 s |

**How it was scored.** An answer counts as grounded if one of its citations points inside
the function that holds the correct code. The first version only accepted citations
containing the function's first line, which favoured CodeCite's chunk-style citations and
under-scored Code0's precise line citations (7/13). I found and fixed that bias before
comparing.

**Hand checks of every automatic miss**
- Code0 q05: correct. It named the file once and then cited "lines X-Y", which the parser can't match.
- Code0 q13: correct. It explained cookie persistence from the source code instead of the docs page I labelled.
- CodeCite q07: a real miss. Retrieval never surfaces `Response.raise_for_status`.

**Worth noting**
- On q04, Code0 pointed out that my question had a false premise (`cert` is not read from
  environment variables). CodeCite answered the question as worded.
- Code0's citations are clickable links to the exact line.
- 13 questions is a small set. These numbers show where each system is strong, not a definitive ranking.