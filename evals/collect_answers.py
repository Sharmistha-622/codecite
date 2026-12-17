"""Turn a folder of pasted answers (q01.txt, q02.txt, ...) into a JSONL file for run_eval.py.

Pasting a long, multi-line answer straight into JSON breaks it (quotes and newlines
must be escaped). So paste each answer into its own .txt file, and let this script
do the escaping.

  python evals/collect_answers.py evals/code0 evals/code0_answers.jsonl
  python evals/run_eval.py external --answers evals/code0_answers.jsonl
"""
import json
import os
import sys

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python evals/collect_answers.py <folder of qNN.txt> <output.jsonl>")
    folder, out = sys.argv[1], sys.argv[2]
    files = sorted(f for f in os.listdir(folder) if f.startswith("q") and f.endswith(".txt"))
    written = 0
    with open(out, "w", encoding="utf-8") as f:
        for fn in files:
            with open(os.path.join(folder, fn), encoding="utf-8") as g:
                answer = g.read().strip()
            if not answer:
                print(f"skipped {fn}: empty")
                continue
            f.write(json.dumps({"id": fn[:-4], "answer": answer}) + "\n")
            written += 1
    print(f"wrote {written} answers to {out}")
