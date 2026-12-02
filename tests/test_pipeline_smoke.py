"""End-to-end offline run (mock teachers and judges, hashing embedder), stages data..pairs."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from crd import stages
from crd.config import load_config
from crd.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


class TestSmokePipeline(unittest.TestCase):
    def test_all_stages(self):
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(ROOT)
            try:
                cfg = load_config(ROOT / "configs" / "smoke.yaml", [f"run_dir={d}"])
                for name in stages.ORDER[:-1]:
                    stages.get(name).run(cfg)
                # second pass must resume without new work or duplicate rows
                stages.get("cross_feedback").run(cfg)
            finally:
                os.chdir(cwd)
            run = Path(d)
            problems = list(read_jsonl(run / "problems.jsonl"))
            chains = list(read_jsonl(run / "chains.jsonl"))
            n_teachers, rounds = len(cfg["teachers"]), cfg["cross_feedback"]["rounds"]
            self.assertEqual(len(chains), len(problems) * n_teachers * (rounds + 1))
            self.assertEqual(len({c["chain_id"] for c in chains}), len(chains))
            scored = list(read_jsonl(run / "scored.jsonl"))
            self.assertEqual(len(scored), len(chains))
            for r in scored:
                for s in r["steps"]:
                    self.assertEqual(len(s["judge_scores"]), 4)  # 2 judges x 2 samples
            stitched = list(read_jsonl(run / "stitched.jsonl"))
            self.assertEqual(len(stitched), len(problems))
            ok = [s for s in stitched if not s.get("error")]
            self.assertTrue(all(s["response"].startswith("<think>") for s in ok))
            self.assertTrue(all(all(k["score"] >= cfg["thinking_path"]["tau"] for k in s["kept"]) for s in ok))
            for B in cfg["budget"]["stages"]:
                pairs = list(read_jsonl(run / f"pairs_B{B}.jsonl"))
                self.assertTrue(pairs)
                self.assertTrue(all(p["v_chosen"] > p["v_rejected"] and p["weight"] > 0 for p in pairs))
            stats = json.loads((run / "stats" / "thinking_path.json").read_text())
            self.assertEqual(stats["problems"], len(problems))


if __name__ == "__main__":
    unittest.main()
