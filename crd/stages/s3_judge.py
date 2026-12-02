"""Stage 3 (C2, paper Sec. 2.2): split each chain into steps; every judge scores every step
`samples_per_judge` times with the App. B prompt (Problem, Previous Steps, Current Step); the scores
are combined with a 25% trimmed mean; steps after the divergence point of a chain that failed
verification are penalized. Output: run_dir/scored.jsonl.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..backends import build_llm, with_retries
from ..config import run_path
from ..io import JsonlAppender, latest_by, read_jsonl, write_json
from ..parsing import parse_judge_score
from ..prompts import judge_messages
from ..scoring import apply_divergence_penalty, trimmed_mean
from ..steps import split_chain_record


def _score(judge, messages, sample: int, max_retries: int):
    """One judge sample; a reply without a parsable score is retried once with another seed."""
    for seed in (sample, sample + 1000):
        try:
            resp = with_retries(lambda: judge.generate(messages, seed=seed), max_retries)
        except Exception as e:
            print(f"[judge] {judge.name} failed: {e}", file=sys.stderr)
            return None
        s = parse_judge_score(resp["text"])
        if s is not None:
            return s
    return None


def run(cfg: dict) -> dict:
    problems = {p["id"]: p for p in read_jsonl(run_path(cfg, "problems.jsonl"))}
    chains = {k: v for k, v in latest_by(run_path(cfg, "chains.jsonl"), "chain_id").items() if not v.get("error")}
    verified = latest_by(run_path(cfg, "verified.jsonl"), "chain_id")
    out = run_path(cfg, "scored.jsonl")
    done = latest_by(out, "chain_id")
    jc = cfg["judging"]
    vc = jc["verification"]
    judges = [build_llm(j, "judge", run_path(cfg, "cache")) for j in jc["judges"]]
    S, retries = jc["samples_per_judge"], jc.get("max_retries", 3)
    todo = [c for cid, c in chains.items() if cid not in done]
    batch = jc.get("batch_chains", 32)

    with ThreadPoolExecutor(jc.get("concurrency", 16)) as ex, JsonlAppender(out) as w:
        for b in range(0, len(todo), batch):
            chunk = todo[b:b + batch]
            steps_of, futs = {}, {}
            for c in chunk:
                p = problems[c["problem_id"]]
                steps = split_chain_record(c, cfg["steps"])
                steps_of[c["chain_id"]] = steps
                for t, step in enumerate(steps):
                    msgs = judge_messages(p["problem"], p["domain"], steps[:t], step)
                    for j in judges:
                        for s in range(S):
                            futs[ex.submit(_score, j, msgs, s, retries)] = (c["chain_id"], t, j.name, s)
            raw = defaultdict(list)
            for f in as_completed(futs):
                cid, t, jname, s = futs[f]
                raw[(cid, t)].append({"judge": jname, "sample": s, "score": f.result()})
            for c in chunk:
                cid, steps = c["chain_id"], steps_of[c["chain_id"]]
                agg = [trimmed_mean([x["score"] for x in raw[(cid, t)]], jc.get("trim_fraction", 0.25))
                       for t in range(len(steps))]
                correct = verified.get(cid, {}).get("correct")
                final, div = apply_divergence_penalty(agg, correct, vc["divergence_threshold"], vc["penalty"])
                has_answer = bool(c.get("answer"))
                row = {
                    "chain_id": cid, "problem_id": c["problem_id"], "teacher": c["teacher"], "round": c["round"],
                    "domain": c["domain"], "think": c["think"], "answer": c["answer"],
                    "correct": correct, "divergence": div,
                    "steps": [{"text": st, "is_answer": has_answer and t == len(steps) - 1,
                               "judge_scores": sorted(raw[(cid, t)], key=lambda x: (x["judge"], x["sample"])),
                               "score_agg": agg[t], "score": final[t]} for t, st in enumerate(steps)],
                    "n_missing": sum(x["score"] is None for t in range(len(steps)) for x in raw[(cid, t)]),
                }
                w.write(row)
                done[cid] = row
            print(f"[judge] {min(b + batch, len(todo))}/{len(todo)} chains", file=sys.stderr)

    rows = list(done.values())
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    stats = {
        "chains": len(rows),
        "steps": sum(len(r["steps"]) for r in rows),
        "missing_judge_scores": sum(r["n_missing"] for r in rows),
        "mean_step_score_by_round": {k: mean([s["score"] for r in rows if r["round"] == k for s in r["steps"]
                                              if s["score"] is not None])
                                     for k in sorted({r["round"] for r in rows})},
        "mean_step_score_correct_vs_wrong": {
            str(v): mean([s["score"] for r in rows if r["correct"] is v for s in r["steps"] if s["score"] is not None])
            for v in (True, False)},
        "penalized_chains": sum(r["divergence"] is not None for r in rows),
    }
    write_json(run_path(cfg, "stats/judge.json"), stats)
    return stats
