"""Stage 5 (C4 + C5 data, paper Sec. 2.4): per problem, candidates = the stitched trajectory + every
scored chain. For each budget stage B (32K -> 10K -> 1K), quality v_R is multiplied by
exp(-alpha * max(0, length - B)), pairs are built, and weights w = (e^{beta dv} - 1) / Z are attached.
Outputs: run_dir/pairs_B{B}.jsonl per stage, and run_dir/sft.jsonl (stitched trajectories, for the
same-data SFT baseline).
"""
from __future__ import annotations

from collections import defaultdict

from ..config import run_path
from ..io import latest_by, read_jsonl, write_json, write_jsonl
from ..parsing import chain_text
from ..prompts import student_prompt
from ..rqo import budget_penalty, build_pairs, chain_quality, pair_weights


def make_length_fn(budget_cfg: dict, student: str):
    if budget_cfg.get("length_unit", "tokenizer") == "approx":
        return lambda text: (len(text) + 3) // 4
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(student)
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def run(cfg: dict) -> dict:
    problems = {p["id"]: p for p in read_jsonl(run_path(cfg, "problems.jsonl"))}
    scored = latest_by(run_path(cfg, "scored.jsonl"), "chain_id")
    stitched = {k: v for k, v in latest_by(run_path(cfg, "stitched.jsonl"), "problem_id").items()
                if not v.get("error")}
    rq, bud = cfg["rqo"], cfg["budget"]
    length = make_length_fn(bud, cfg["train"]["student"])

    cands = defaultdict(list)
    for r in scored.values():
        resp = chain_text(r["think"], r["answer"])
        cands[r["problem_id"]].append({"id": r["chain_id"], "response": resp, "is_stitched": False,
                                       "v": chain_quality([s["score"] for s in r["steps"]], rq["quality"]),
                                       "len": length(resp)})
    for pid, s in stitched.items():
        cands[pid].append({"id": f"{pid}|stitched", "response": s["response"], "is_stitched": True,
                           "v": chain_quality([n["score"] for n in s["kept"]], rq["quality"]),
                           "len": length(s["response"])})

    stats = {"problems_with_candidates": len(cands), "stages": {}}
    for B in bud["stages"]:
        items = []
        for pid, cs in cands.items():
            staged = [dict(c, v=budget_penalty(c["v"], c["len"], B, bud["alpha"])) for c in cs]
            for win, lose, dv in build_pairs(staged, rq["pairs"], rq["max_pairs_per_problem"], rq["min_margin"]):
                items.append((pid, win, lose, dv))
        w_max = rq.get("w_max", 1.0 + rq.get("eps_clip", 0.2))
        weights = pair_weights([x[3] for x in items], rq["beta"], rq.get("z_norm", "mean"), w_max)
        rows = [{"problem_id": pid, "budget": B, "prompt": student_prompt(problems[pid]),
                 "chosen": win["response"], "rejected": lose["response"],
                 "chosen_id": win["id"], "rejected_id": lose["id"],
                 "v_chosen": round(win["v"], 6), "v_rejected": round(lose["v"], 6), "delta": round(dv, 6),
                 "weight": round(w, 6), "len_chosen": win["len"], "len_rejected": lose["len"]}
                for (pid, win, lose, dv), w in zip(items, weights)]
        write_jsonl(run_path(cfg, f"pairs_B{B}.jsonl"), rows)
        n_pairs = defaultdict(int)
        for r in rows:
            n_pairs[r["problem_id"]] += 1
        stats["stages"][B] = {
            "pairs": len(rows),
            "problems_without_pairs": sum(1 for pid in cands if n_pairs[pid] == 0),
            "chosen_is_stitched": sum(r["chosen_id"].endswith("|stitched") for r in rows),
            "weight_max": max((r["weight"] for r in rows), default=None),
            "mean_len_chosen": round(sum(r["len_chosen"] for r in rows) / len(rows), 1) if rows else None,
        }
    sft = [{"problem_id": pid, "prompt": student_prompt(problems[pid]), "response": s["response"]}
           for pid, s in stitched.items()]
    stats["sft_rows"] = write_jsonl(run_path(cfg, "sft.jsonl"), sft)
    write_json(run_path(cfg, "stats/pairs.json"), stats)
    return stats
