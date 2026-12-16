"""Citation parsing and verification.

The model is told to cite as [path:start-end]. After it answers, every citation
is checked against the chunks it was actually shown. A citation that points
outside that evidence is reported as unsupported, so a hallucinated reference
is caught instead of shown to the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ingest import Chunk

# matches [src/requests/sessions.py:127-157], src/requests/sessions.py:127, `sessions.py#L127`
CITE = re.compile(r"([\w./-]+\.\w+)(?::|#L)(\d+)(?:\s*[-–]\s*L?(\d+))?")


@dataclass
class Citation:
    path: str
    start: int
    end: int
    supported: bool = False


def parse(text: str) -> list[Citation]:
    seen, out = set(), []
    for m in CITE.finditer(text):
        path, s = m.group(1), int(m.group(2))
        e = int(m.group(3)) if m.group(3) else s
        key = (path, s, e)
        if key not in seen:
            seen.add(key)
            out.append(Citation(path, s, max(s, e)))
    return out


def _same_file(cited: str, real: str) -> bool:
    cited, real = cited.lstrip("./"), real.lstrip("./")
    return real == cited or real.endswith("/" + cited) or cited.endswith("/" + real)


def verify(citations: list[Citation], evidence: list[Chunk]) -> list[Citation]:
    for c in citations:
        c.supported = any(
            _same_file(c.path, ch.path) and c.start <= ch.end and c.end >= ch.start
            for ch in evidence
        )
    return citations


def covers(citations: list[Citation], gold_path: str, gold_line: int) -> bool:
    return any(_same_file(c.path, gold_path) and c.start <= gold_line <= c.end for c in citations)
