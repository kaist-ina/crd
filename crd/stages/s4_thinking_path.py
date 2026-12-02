"""Stage 4 (C3, paper Sec. 2.3): per problem, stitch steps across all candidate chains with the
Thinking Path DP. Output: run_dir/stitched.jsonl (one row per problem).

Stats include the paper's App. I style count for this run: problems whose round-0 chains were all
wrong, and how many of them have a correct stitched trajectory (cross-feedback effect included).
"""
from __future__ import annotations

from collections import defaultdict

from ..backends import build_embedder
from ..config import run_path
from ..io import JsonlAppender, latest_by, read_jsonl, write_json
from ..parsing import chain_text
from ..thinking_path import thinking_path
from ..verify import check_chain

CANDIDATES = {
    "all_rounds": lambda r, K: True,
    "last_round": lambda r, K: r["round"] == K,
    "initial_only": lambda r, K: r["round"] == 0,
}


def run(cfg: dict) -> dict:
    problems = {p["id"]: p for p in read_jsonl(run_path(cfg, "problems.jsonl"))}
    scored = latest_by(run_path(cfg, "scored.jsonl"), "chain_id")
    tp = cfg["thinking_path"]
    K = cfg["cross_feedback"]["rounds"]
    keep = CANDIDATES[tp.get("candidates", "all_rounds")]
    by_problem = defaultdict(list)
    for r in scored.values():
        if keep(r, K):
            by_problem[r["problem_id"]].append(r)
    embedder = build_embedder(cfg["embedder"])
    out = run_path(cfg, "stitched.jsonl")
    done = latest_by(out, "problem_id")
    timeout = cfg["judging"]["verification"].get("code_timeout_s", 5)

    with JsonlAppender(out) as w:
        for pid, rows in by_problem.items():
            if pid in done and not done[pid].get("error"):
                continue
            rows.sort(key=lambda r: (r["round"], r["teacher"]))
            chains = [[{"text": s["text"], "score": s["score"], "is_answer": s["is_answer"]} for s in r["steps"]]
                      for r in rows]
            res = thinking_path(chains, embedder.embed_many, lam=tp["lambda"], tau=tp["tau"],
                                eps=tp.get("epsilon", 1e-9), sim_threshold=tp.get("sim_threshold", 0.5),
                                lookahead=tp.get("lookahead", 2), merged_score=tp.get("merged_score", "mean"),
                                end_anywhere=tp.get("end_anywhere", False))
            k0 = [r["correct"] for r in rows if r["round"] == 0 and r["correct"] is not None]
            pre = {"k0_all_wrong": bool(k0) and not any(k0), "any_candidate_correct": any(r["correct"] for r in rows)}
            if not res["kept"]:
                row = {"problem_id": pid, "error": "empty path after tau filter", "pre": pre}
                w.write(row)
                done[pid] = row
                continue
            path, kept = res["path"], res["kept"]
            end = rows[path[-1]["chain"]]
            think = "\n\n".join(n["text"] for n in kept if not n["is_answer"])
            answer = end["answer"]
            verdict = check_chain(problems[pid], {"think": think, "answer": answer}, timeout)
            row = {
                "problem_id": pid,
                "think": think,
                "answer": answer,
                "response": chain_text(think, answer),
                "kept": [{"chain_id": rows[n["chain"]]["chain_id"], "src": n["src"], "score": n["score"],
                          "is_answer": n["is_answer"]} for n in kept],
                "answer_kept": any(n["is_answer"] for n in kept),
                "path_len": len(path),
                "n_dropped": len(path) - len(kept),
                "n_switches": sum(a["chain"] != b["chain"] for a, b in zip(path, path[1:])),
                "chains_used": sorted({rows[n["chain"]]["chain_id"] for n in path}),
                "dp_score": res["score"],
                "correct": verdict["correct"],
                "pre": pre,
            }
            w.write(row)
            done[pid] = row

    rows = list(done.values())
    ok = [r for r in rows if not r.get("error")]
    k0_wrong = [r for r in rows if r.get("pre", {}).get("k0_all_wrong")]
    stats = {
        "problems": len(rows),
        "empty_paths": len(rows) - len(ok),
        "stitched_correct": sum(r["correct"] is True for r in ok),
        "stitched_verifiable": sum(r["correct"] is not None for r in ok),
        "with_chain_switch": sum(r["n_switches"] > 0 for r in ok),
        "mean_dropped_steps": round(sum(r["n_dropped"] for r in ok) / len(ok), 3) if ok else None,
        "k0_all_wrong": len(k0_wrong),
        "k0_all_wrong_then_stitched_correct": sum(r.get("correct") is True for r in k0_wrong),
    }
    write_json(run_path(cfg, "stats/thinking_path.json"), stats)
    return stats
