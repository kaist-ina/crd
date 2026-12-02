"""Stage 1 (C1, paper Sec. 2.1): round k=0, each teacher solves each problem; rounds k=1..K, each teacher
reviews the other teachers' round k-1 chains with the App. A prompt and writes an improved chain.
All rounds are kept: N teachers x (K+1) chains per problem. Output: run_dir/chains.jsonl.
"""
from __future__ import annotations

import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..backends import build_llm, with_retries
from ..config import run_path
from ..io import JsonlAppender, latest_by, read_jsonl, write_json
from ..parsing import chain_text, parse_teacher_output
from ..prompts import initial_messages, review_messages


def chain_id(problem_id: str, teacher: str, k: int) -> str:
    return f"{problem_id}|{teacher}|r{k}"


def _call(teacher, messages, problem, k, peer_ids, cf) -> dict:
    row = {"chain_id": chain_id(problem["id"], teacher.name, k), "problem_id": problem["id"],
           "domain": problem["domain"], "teacher": teacher.name, "round": k, "peer_chain_ids": peer_ids}
    try:
        resp = with_retries(lambda: teacher.generate(messages), cf.get("max_retries", 5))
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    parsed = parse_teacher_output(resp["text"])
    think = parsed["think"] or ""
    if k == 0 and cf.get("chain_source") == "reasoning" and resp.get("reasoning"):
        think = resp["reasoning"]
    row.update(think=think, answer=parsed["answer"], text=chain_text(think, parsed["answer"]),
               review=parsed["review"], verdict=parsed["verdict"], hidden_reasoning=resp.get("reasoning"),
               raw_text=resp["text"], usage=resp.get("usage"), finish_reason=resp.get("finish_reason"))
    if not think.strip():
        row["error"] = "empty chain"
    return row


def run(cfg: dict) -> dict:
    problems = list(read_jsonl(run_path(cfg, "problems.jsonl")))
    out = run_path(cfg, "chains.jsonl")
    teachers = [build_llm(t, "teacher", run_path(cfg, "cache")) for t in cfg["teachers"]]
    names = [t.name for t in teachers]
    if len(set(names)) != len(names):
        raise ValueError(f"teacher names must be unique: {names}")
    cf = cfg["cross_feedback"]
    rows = latest_by(out, "chain_id")
    log = {}
    with JsonlAppender(out) as w, ThreadPoolExecutor(cf.get("concurrency", 8)) as ex:
        for k in range(cf["rounds"] + 1):
            futs, skipped = [], 0
            for p in problems:
                for t in teachers:
                    cid = chain_id(p["id"], t.name, k)
                    if cid in rows and not rows[cid].get("error"):
                        continue
                    if k == 0:
                        msgs, peer_ids = initial_messages(p["problem"], p["domain"]), []
                    else:
                        peer_ids = [chain_id(p["id"], o.name, k - 1) for o in teachers if o is not t]
                        peers = [rows.get(x) for x in peer_ids]
                        if any(r is None or r.get("error") for r in peers):
                            skipped += 1
                            continue
                        msgs = review_messages(p["problem"], p["domain"], [r["text"] for r in peers])
                    futs.append(ex.submit(_call, t, msgs, p, k, peer_ids, cf))
            for n, f in enumerate(as_completed(futs), 1):
                row = f.result()
                w.write(row)
                rows[row["chain_id"]] = row
                if n % 500 == 0:
                    print(f"[cross_feedback] round {k}: {n}/{len(futs)}", file=sys.stderr)
            log[f"round_{k}"] = {"calls": len(futs), "skipped_peer_missing": skipped}

    stats = {"calls": log, "rounds": {}}
    for k in range(cf["rounds"] + 1):
        rk = [r for r in rows.values() if r["round"] == k]
        stats["rounds"][k] = {"chains": len(rk), "errors": sum(bool(r.get("error")) for r in rk),
                              "verdicts": dict(Counter(r.get("verdict") for r in rk if k > 0))}
    write_json(run_path(cfg, "stats/cross_feedback.json"), stats)
    return stats
