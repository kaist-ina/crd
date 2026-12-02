"""Stage 2: check every chain's final answer (math/stem answer match, code tests, logic scorer).
Output: run_dir/verified.jsonl. The stats give the paper's Sec. 2.1 comparison (round 0 vs round K
accuracy, both teachers pooled) for this run.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from ..config import run_path
from ..io import JsonlAppender, latest_by, read_jsonl, write_json
from ..verify import check_chain


def _check(args):
    problem, chain, timeout = args
    return chain["chain_id"], check_chain(problem, chain, timeout)


def accuracy_table(chains: dict, verified: dict) -> dict:
    """{domain: {round: {"pooled": acc, "n": n, teacher: acc}}} over chains with a verdict."""
    tab = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for cid, c in chains.items():
        v = verified.get(cid)
        if not v or v.get("correct") is None:
            continue
        cell = tab[c["domain"]][c["round"]]
        cell["pooled"].append(bool(v["correct"]))
        cell[c["teacher"]].append(bool(v["correct"]))
    return {d: {k: {**{name: round(sum(x) / len(x), 4) for name, x in cell.items()}, "n": len(cell["pooled"])}
                for k, cell in sorted(rounds.items())} for d, rounds in tab.items()}


def run(cfg: dict) -> dict:
    problems = {p["id"]: p for p in read_jsonl(run_path(cfg, "problems.jsonl"))}
    chains = {k: v for k, v in latest_by(run_path(cfg, "chains.jsonl"), "chain_id").items() if not v.get("error")}
    out = run_path(cfg, "verified.jsonl")
    done = latest_by(out, "chain_id")
    timeout = cfg["judging"]["verification"].get("code_timeout_s", 5)
    args = [(problems[c["problem_id"]], {"chain_id": cid, "think": c["think"], "answer": c["answer"]}, timeout)
            for cid, c in chains.items() if cid not in done]
    workers = cfg.get("verify", {}).get("workers", 1)
    with JsonlAppender(out) as w:
        def write_all(results):
            for cid, res in results:
                row = {"chain_id": cid, **res}
                w.write(row)
                done[cid] = row

        if workers <= 1:
            write_all(map(_check, args))
        else:
            with ProcessPoolExecutor(workers) as pool:
                write_all(pool.map(_check, args, chunksize=16))
    stats = {"accuracy": accuracy_table(chains, done),
             "unverifiable": sum(1 for cid in chains if done.get(cid, {}).get("correct") is None)}
    write_json(run_path(cfg, "stats/verify.json"), stats)
    return stats
