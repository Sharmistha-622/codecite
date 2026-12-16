"""Ask from the terminal:  python cli.py /path/to/repo "How are redirects handled?" """
import sys

from codecite.agent import ask, build
from codecite.retrieve import Retriever

if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('usage: python cli.py <repo> "<question>"')
    agent = build(Retriever(sys.argv[1]))
    s = ask(agent, sys.argv[2])
    print(s["answer"])
    print("\n--- trace ---")
    print("\n".join(s["trace"]))
