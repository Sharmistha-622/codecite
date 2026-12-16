# Your step-by-step plan (about 4 days)

The goal: by day 4, send Shafan a GitHub repo, a 2-minute demo video, a
results table with **Code0 in it**, and honest product feedback.

Keep a file called `code0-notes.md` open the whole time. Every time Code0
delights or annoys you, write one line: what you did, what happened, and a
screenshot name. That file *becomes* your feedback message.

---

## Day 1 — Set up and get the baseline (2–3 hours)

1. **Install the tools**
   - VS Code ≥ 1.90 → Extensions → install **CodeZero AI IDE**.
   - Code0 runs agent turns through Claude Code:
     `npm install -g @anthropic-ai/claude-code`, then run `claude` once to sign in.
   - Open the CodeZero icon and sign in with a Frigga account. If you have
     no access, email hello@frigga.cloud or ask Shafan. (Note this in your
     notes: onboarding friction is useful feedback.)
2. **Create the repo**
   - Unzip CodeCite, `git init`, push to a **new public GitHub repo** under your name.
   - `git clone --depth 1 --branch v2.32.3 https://github.com/psf/requests ../requests`
   - `pip install -r requirements.txt`
3. **Read the code with Code0 instead of on your own**
   - In Code0 **Chat**, ask: "Explain the flow of codecite/agent.py, node by node."
   - In **Functions**, trace `ask` → `retrieve` → `Retriever.search`.
   - You must be able to explain every file in an interview. Don't skip this.
4. **Baseline**
   - `python evals/run_eval.py retrieval --no-vector`
   - You should get **hit@1 17%, hit@5 58%, MRR 0.35**. Commit.

## Day 2 — Improve retrieval with Code0's Planned mode (3–4 hours)

Look at the eval output: the top results are often `tests/` and `docs/`
instead of the source code. That's your first fix.

5. **Switch Code0 to Planned mode** and ask:
   > "In codecite/retrieve.py, down-weight chunks under tests/ and docs/ when
   > ranking (make the weight configurable). Verification: run
   > `python evals/run_eval.py retrieval --no-vector`."
   Review the plan, approve it, and record how the plan gate felt.
   *Expected: hit@1 rises to ~50%.*
6. **Turn on hybrid search**: remove `--no-vector` (Chroma downloads a small
   embedding model the first time). Record the numbers.
7. **One more idea of your own** (pick one):
   - add a symbol-name exact-match boost (if the query contains an identifier, rank its definition first)
   - add a cross-encoder or LLM re-ranker over the top 20
   - include the class header with each method chunk
   Commit each change separately with its numbers in the commit message.
   A results table with several rows is impressive.

## Day 3 — Agent evals, and Code0 vs CodeCite (3–4 hours)

8. **Run the full agent**: put a free OpenRouter key in `.env`, then
   `python evals/run_eval.py agent`. Fill in the README table.
9. **Benchmark Code0's own Chat**
   - Open `../requests` in VS Code with Code0.
   - Ask Code0 Chat the 12 questions in `evals/requests_v2.32.3.jsonl`.
   - Paste each answer into `evals/code0_answers.jsonl`; start from the template.
   - `python evals/run_eval.py external --answers evals/code0_answers.jsonl`
   - **Be fair and kind in how you report it.** If Code0 wins, say so. If it
     misses, the specific misses are the most valuable thing you can give
     him, because they're things his team can fix.
10. **Try the reviewer agent**: ask Code0 to "use the rag-reviewer agent on my
    last commit." Note whether Code0 picks up `.claude/agents/`. Either answer
    is useful feedback.

## Day 4 — Package it and send (2 hours)

11. **README**: fill in both results tables and the "Built with CodeZero" section.
12. **Demo video (2 minutes max, Loom)**
    - 0:00 the problem: assistants that cite the wrong code
    - 0:20 one question answered, with the trace showing grade → rewrite → retrieve
    - 0:50 a fake citation being flagged
    - 1:10 the results table, including Code0
    - 1:40 one thing you'd build next for Code0
13. **Optional but strong**: deploy the FastAPI app on Render or Railway with a
    small public demo link.
14. **Send the message**: use the draft from our chat. Add the repo, the video,
    your 3 best feedback points from `code0-notes.md`, and the results table.
    Then ask for a 15-minute call.

---

### Interview questions to prepare for
- Why chunk by AST instead of fixed windows? What breaks for very long functions?
- Why RRF instead of adding BM25 and cosine scores?
- What does the grader cost per question, and how would you cut it?
- How would you scale this to an organisation-wide, multi-repo index (Code0's real problem)?
- 12 questions is a small eval set. How would you grow it without hand-labelling?
