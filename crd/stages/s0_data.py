"""Stage 0: load and validate a user-provided JSONL problem file, with optional 13-gram decontamination."""
from __future__ import annotations

from collections import Counter

from ..config import run_path
from ..data.decontam import OverlapIndex
from ..io import read_jsonl, write_json, write_jsonl

REQUIRED = ("id", "domain", "problem")
DOMAINS = {"math", "code", "logic", "stem"}


def _check(p: dict) -> dict:
    for k in REQUIRED:
        if not p.get(k):
            raise ValueError(f"problem missing {k!r}: {str(p)[:200]}")
    if p["domain"] not in DOMAINS:
        raise ValueError(f"unknown domain {p['domain']!r} in {p['id']}")
    p.setdefault("answer", None)
    p.setdefault("tests", None)
    p.setdefault("meta", {})
    return p


def _decontaminate(problems: list[dict], dcfg: dict) -> tuple[list[dict], dict[str, int]]:
    eval_files = dcfg.get("decontam", {}).get("eval_files") or {}
    if not eval_files:
        return problems, {}
    eval_sets = {
        name: [r.get("problem") or r.get("question") or "" for r in read_jsonl(path)]
        for name, path in eval_files.items()
    }
    index = OverlapIndex(eval_sets, int(dcfg.get("decontam", {}).get("ngram", 13)))
    clean, hits = [], {}
    for p in problems:
        h = index.hit(p["problem"])
        if h:
            hits[h] = hits.get(h, 0) + 1
        else:
            clean.append(p)
    return clean, hits


def run(cfg: dict) -> dict:
    dcfg = cfg.get("data", {})
    src = dcfg.get("problems_file")
    if not src:
        raise ValueError(
            "data.problems_file is required: provide a JSONL file matching the standard CRD problem schema "
            "(see recipes/example_data_config.yaml and tests/fixtures/toy_problems.jsonl)."
        )
    problems = [_check(p) for p in read_jsonl(src)]
    ids = [p["id"] for p in problems]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate problem ids")

    problems, overlap_removed = _decontaminate(problems, dcfg)
    write_jsonl(run_path(cfg, "problems.jsonl"), problems)
    stats = {
        "source_file": src,
        "n_problems": len(problems),
        "by_domain": dict(Counter(p["domain"] for p in problems)),
        "overlap_removed": overlap_removed,
    }
    write_json(run_path(cfg, "stats/data.json"), stats)
    return stats
