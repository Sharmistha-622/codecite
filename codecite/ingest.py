"""Turn a repository into chunks that each know exactly where they came from.

Python files are split along the syntax tree (one chunk per function, method or
class header), so a citation points at a real symbol. Everything else is split
into overlapping line windows.
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass, asdict

TEXT_EXTS = {".py", ".md", ".rst", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml",
             ".json", ".js", ".ts", ".tsx", ".jsx", ".go", ".java", ".rs", ".sql", ".sh"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
             ".mypy_cache", ".pytest_cache", ".codecite_index", ".tox"}
WINDOW, OVERLAP = 60, 15
MAX_CHUNK_LINES = 120  # very long functions are split so chunks stay focused


@dataclass
class Chunk:
    id: str
    path: str        # relative to repo root, forward slashes
    start: int       # 1-based, inclusive
    end: int         # 1-based, inclusive
    symbol: str      # e.g. "Session.get_adapter", or "" for window chunks
    text: str

    def header(self) -> str:
        sym = f" ({self.symbol})" if self.symbol else ""
        return f"{self.path}:{self.start}-{self.end}{sym}"

    def to_dict(self) -> dict:
        return asdict(self)


def _windows(path: str, lines: list[str], symbol: str = "", offset: int = 0) -> list[Chunk]:
    out, i = [], 0
    while i < len(lines):
        j = min(i + WINDOW, len(lines))
        s, e = offset + i + 1, offset + j
        out.append(Chunk(f"{path}:{s}-{e}", path, s, e, symbol, "".join(lines[i:j])))
        if j == len(lines):
            break
        i = j - OVERLAP
    return out


def _python_chunks(path: str, source: str) -> list[Chunk]:
    lines = source.splitlines(keepends=True)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _windows(path, lines)

    chunks: list[Chunk] = []
    covered: set[int] = set()

    def add(node: ast.AST, symbol: str, end: int | None = None) -> None:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        end = end or node.end_lineno
        body = lines[start - 1:end]
        if len(body) > MAX_CHUNK_LINES:
            chunks.extend(_windows(path, body, symbol, offset=start - 1))
        else:
            chunks.append(Chunk(f"{path}:{start}-{end}", path, start, end, symbol, "".join(body)))
        covered.update(range(start, end + 1))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, node.name)
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            # class header: everything up to the first method (docstring, attributes)
            header_end = (methods[0].lineno - 1) if methods else node.end_lineno
            add(node, node.name, end=max(node.lineno, header_end))
            for m in methods:
                add(m, f"{node.name}.{m.name}")

    # module-level code that isn't inside a def/class (constants, imports, config)
    loose, run = [], []
    for n in range(1, len(lines) + 1):
        if n not in covered and lines[n - 1].strip():
            run.append(n)
        elif run:
            loose.append(run); run = []
    if run:
        loose.append(run)
    for r in loose:
        s, e = r[0], r[-1]
        chunks.extend(_windows(path, lines[s - 1:e], "<module>", offset=s - 1))
    return chunks


def chunk_repo(root: str) -> list[Chunk]:
    root = os.path.abspath(root)
    chunks: list[Chunk] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in TEXT_EXTS:
                continue
            full = os.path.join(dirpath, fn)
            if os.path.getsize(full) > 400_000:
                continue
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            try:
                with open(full, encoding="utf-8") as f:
                    src = f.read()
            except (UnicodeDecodeError, OSError):
                continue
            if ext == ".py":
                chunks.extend(_python_chunks(rel, src))
            else:
                chunks.extend(_windows(rel, src.splitlines(keepends=True)))
    return chunks
