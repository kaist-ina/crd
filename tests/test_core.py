import math
import tempfile
import unittest
from pathlib import Path

from crd.config import load_config
from crd.parsing import extract_code, extract_final_answer, last_boxed, parse_judge_score, parse_teacher_output
from crd.prompts import judge_messages, review_messages
from crd.rqo import EMAZNormalizer, budget_penalty, build_pairs, chain_quality, pair_weights
from crd.scoring import apply_divergence_penalty, normalize, trimmed_mean
from crd.steps import split_steps
from crd.verify import logic_equal, math_equal


class TestScoring(unittest.TestCase):
    def test_trimmed_mean_drops_min_and_max_of_four(self):
        self.assertEqual(trimmed_mean([1.0, 5.0, 6.0, 10.0]), 5.5)  # paper: 25% trimmed mean of 4 scores

    def test_trimmed_mean_missing(self):
        self.assertEqual(trimmed_mean([None, 4.0, None, 6.0]), 5.0)
        self.assertIsNone(trimmed_mean([None, None]))

    def test_divergence_penalty_only_when_wrong(self):
        s = [9.0, 8.0, 4.0, 8.0, 9.0]
        self.assertEqual(apply_divergence_penalty(s, True)[0], s)
        self.assertEqual(apply_divergence_penalty(s, None)[0], s)
        out, d = apply_divergence_penalty(s, False, threshold=6.0, penalty=0.5)
        self.assertEqual(d, 2)
        self.assertEqual(out, [9.0, 8.0, 4.0, 4.0, 4.5])

    def test_divergence_falls_back_to_lowest_step(self):
        out, d = apply_divergence_penalty([9.0, 7.0, 8.0], False, threshold=6.0, penalty=0.5)
        self.assertEqual((d, out), (1, [9.0, 7.0, 4.0]))

    def test_normalize(self):
        self.assertEqual(normalize(7.0), 0.7)
        self.assertEqual(normalize(None), 0.0)
        self.assertEqual(normalize(12.0), 1.0)


class TestParsing(unittest.TestCase):
    def test_teacher_output(self):
        p = parse_teacher_output("<review>x\n- Verdict: REJECT_AND_REDO\n</review>\n<think>\na\n\nb\n</think>\n"
                                 "<answer>\\boxed{3}\n</answer>")
        self.assertEqual((p["think"], p["verdict"]), ("a\n\nb", "REJECT_AND_REDO"))
        self.assertEqual(extract_final_answer(p["answer"]), "3")

    def test_missing_think_tag_uses_rest(self):
        self.assertEqual(parse_teacher_output("some reasoning\n<answer>4</answer>")["think"], "some reasoning")

    def test_boxed_nested(self):
        self.assertEqual(last_boxed("a \\boxed{1} b \\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")

    def test_judge_score(self):
        self.assertEqual(parse_judge_score("Score: 8.5\nError Type: None"), 8.5)
        self.assertEqual(parse_judge_score("Score: [11]"), 10.0)
        self.assertIsNone(parse_judge_score("no score here"))

    def test_extract_code(self):
        self.assertEqual(extract_code("x\n```python\nprint(1)\n```\n```python\nprint(2)\n```"), "print(2)")


class TestSteps(unittest.TestCase):
    def test_markers(self):
        t = "Intro line that is long enough to stay.\nStep 1: aaaa bbbb cccc dddd eeee ffff gggg\n" \
            "Step 2: hhhh iiii jjjj kkkk llll mmmm nnnn"
        s = split_steps(t, "42", min_chars=10)
        self.assertEqual(len(s), 4)
        self.assertEqual(s[-1], "Final answer: 42")

    def test_code_fence_not_split(self):
        t = "First paragraph long enough to keep as one step.\n\n```python\nx = 1\n\ny = 2\n```"
        s = split_steps(t, None, min_chars=5)
        self.assertEqual(len(s), 2)
        self.assertIn("y = 2", s[1])

    def test_cap(self):
        t = "\n\n".join(f"paragraph number {i} with enough characters to stand alone" for i in range(30))
        s = split_steps(t, "x", max_steps=20)
        self.assertEqual(len(s), 20)


class TestRQO(unittest.TestCase):
    def test_quality(self):
        self.assertAlmostEqual(chain_quality([10, 5, None]), 1.5)
        self.assertAlmostEqual(chain_quality([10, 5], "mean"), 0.75)

    def test_budget_penalty(self):
        self.assertEqual(budget_penalty(2.0, 900, 1024, 0.01), 2.0)
        self.assertAlmostEqual(budget_penalty(2.0, 1124, 1024, 0.01), 2.0 * math.exp(-1.0))

    def test_pairs_best_vs_rest(self):
        c = [{"id": "a", "v": 3.0}, {"id": "s", "v": 4.0, "is_stitched": True}, {"id": "b", "v": 1.0}]
        p = build_pairs(c, "best_vs_rest", max_pairs=2)
        self.assertEqual([(w["id"], l["id"], d) for w, l, d in p], [("s", "b", 3.0), ("s", "a", 1.0)])
        self.assertEqual(len(build_pairs(c, "all_ordered", max_pairs=0)), 3)
        c[0]["v"] = 5.0
        self.assertEqual(build_pairs(c, "stitched_vs_rest", max_pairs=0)[0][1]["id"], "b")

    def test_weights_mean_one(self):
        w = pair_weights([0.5, 1.0, 2.0], beta=0.1, z_norm="mean", w_max=None)
        self.assertAlmostEqual(sum(w) / 3, 1.0)
        self.assertTrue(w[0] < w[1] < w[2])
        self.assertEqual(pair_weights([0.5, 5.0], beta=0.1, w_max=1.2)[1], 1.2)

    def test_ema_z_normalizer_rebuttal_w4(self):
        norm = EMAZNormalizer(beta=0.1, ema_decay=0.99, eps_clip=0.2)
        w1 = norm.compute_weights([0.5, 1.0, 4.0])
        self.assertEqual(len(w1), 3)
        self.assertLessEqual(max(w1), 1.2)
        self.assertIsNotNone(norm.z_ema)
        z_before = norm.z_ema
        w2 = norm.compute_weights([0.6, 0.8])
        self.assertTrue(all(0.0 < x <= 1.2 for x in w2))
        self.assertNotAlmostEqual(norm.z_ema, z_before)

    def test_min_margin_default_0_5(self):
        c = [{"id": "a", "v": 2.0}, {"id": "b", "v": 1.7}, {"id": "c", "v": 1.0}]
        p = build_pairs(c, "best_vs_rest", max_pairs=2)  # default min_margin=0.5
        self.assertEqual([(w["id"], l["id"]) for w, l, _ in p], [("a", "c")])


class TestVerify(unittest.TestCase):
    def test_math(self):
        self.assertTrue(math_equal("\\frac{1}{2}", "0.5"))
        self.assertTrue(math_equal("42.0", "42"))
        self.assertTrue(math_equal("$x=3$".replace("x=", ""), "3"))
        self.assertFalse(math_equal("41", "42"))
        self.assertFalse(math_equal(None, "42"))

    def test_logic(self):
        self.assertTrue(logic_equal("Yes.", {"answer": "yes"}))
        self.assertFalse(logic_equal("no", {"answer": "yes"}))


class TestPromptsAndConfig(unittest.TestCase):
    def test_prompts_fill(self):
        m = review_messages("P?", "math", ["chain one", "chain two"])
        self.assertIn("[If MATH]", m[1]["content"])
        self.assertEqual(m[1]["content"].count("--- Other Teacher's Output ---"), 2)
        j = judge_messages("How many ways to choose 2 of 5?", "math", ["s1"], "s2")
        self.assertIn("[DOMAIN] combinatorics", j[1]["content"])

    def test_base_and_override(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "configs" / "smoke.yaml", ["thinking_path.lambda=0.5"])
        self.assertEqual(cfg["thinking_path"]["lambda"], 0.5)
        self.assertEqual(cfg["thinking_path"]["tau"], 7.0)  # inherited from default.yaml
        self.assertEqual([t["backend"] for t in cfg["teachers"]], ["mock", "mock"])  # list replaced
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text("a: {b: 1}\n")
            with self.assertRaises(ValueError):
                load_config(p, ["a.b"])


if __name__ == "__main__":
    unittest.main()
