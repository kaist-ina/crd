"""JSONL helpers. Every stage reads and writes JSONL so a run can stop and resume."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Iterable, Iterator


def read_jsonl(path) -> Iterator[dict]:
    """Yield one dict per line. A truncated last line (killed run) is skipped with a warning."""
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[io] skipping unparsable line {n} in {path}", file=sys.stderr)


def write_jsonl(path, rows: Iterable[dict]) -> int:
    """Write all rows atomically (tmp file + rename). Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


class JsonlAppender:
    """Append-only writer for resumable stages: one line per finished unit, flushed at once."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")

    def write(self, row: dict) -> None:
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def done_keys(path, key: str) -> set:
    """Keys already present in an output file, used to skip finished work on resume."""
    p = Path(path)
    if not p.exists():
        return set()
    return {row[key] for row in read_jsonl(p) if key in row and not row.get("error")}


def latest_by(path, key: str) -> dict:
    """Last row per key, preferring rows without "error" (a retry appends a new row)."""
    out: dict = {}
    p = Path(path)
    if not p.exists():
        return out
    for row in read_jsonl(p):
        k = row.get(key)
        if k is None:
            continue
        if row.get("error") and k in out and not out[k].get("error"):
            continue
        out[k] = row
    return out


def stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
