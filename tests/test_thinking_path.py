import math
import unittest

from crd.thinking_path import align_steps, thinking_path, viterbi


def table_embed(table):
    return lambda texts: [table[t] for t in texts]


class TestPaperExample(unittest.TestCase):
    """App. I: A = original chain, B = cross-feedback chain. Expected path A1 A2 B3 B4 B5."""

    def setUp(self):
        self.vec = {
            "A1": [1, 0, 0], "A2": [0.8, 0.6, 0], "A3": [0.45, 0.8, 0.4], "A4": [0.2, 0.7, 0.68],
            "B1": [1, 0, 0], "B2": [0.8, 0.6, 0], "B3": [0.5, 0.85, 0.1], "B4": [0.3, 0.9, 0.3],
            "B5": [0.2, 0.8, 0.55],
        }
        self.A = [{"text": "A1", "score": 9.3}, {"text": "A2", "score": 9.0},
                  {"text": "A3", "score": 3.6}, {"text": "A4", "score": 0.8}]
        self.B = [{"text": "B1", "score": 9.2}, {"text": "B2", "score": 8.9}, {"text": "B3", "score": 9.4},
                  {"text": "B4", "score": 9.1}, {"text": "B5", "score": 8.9}]

    def test_stitch(self):
        res = thinking_path([self.A, self.B], table_embed(self.vec), lam=0.7, tau=7.0, lookahead=1)
        self.assertEqual([n["text"] for n in res["kept"]], ["A1", "A2", "B3", "B4", "B5"])
        self.assertEqual([n["chain"] for n in res["path"]], [0, 0, 1, 1, 1])

    def test_score_matches_formula(self):
        res = thinking_path([self.A, self.B], table_embed(self.vec), lam=0.7, tau=7.0, lookahead=1)

        def cos(a, b):
            return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))

        names = ["A1", "A2", "B3", "B4", "B5"]
        scores = {"A1": 9.3, "A2": 9.0, "B3": 9.4, "B4": 9.1, "B5": 8.9}
        expect = scores["A1"] / 10  # step 0: quality only, as in the App. C pseudocode
        for u, v in zip(names, names[1:]):
            expect += 0.7 * scores[v] / 10 + 0.3 * math.log((1 + cos(self.vec[u], self.vec[v])) / 2 + 1e-9)
        self.assertAlmostEqual(res["score"], expect, places=9)

    def test_tau_filter(self):
        A = [dict(s) for s in self.A]
        B = [dict(s) for s in self.B]
        B[3]["score"] = 6.5  # B4 below tau: stays on the path, dropped from the trajectory
        res = thinking_path([A, B], table_embed(self.vec), tau=7.0, lookahead=1)
        self.assertIn("B4", [n["text"] for n in res["path"]])
        self.assertNotIn("B4", [n["text"] for n in res["kept"]])


class TestAlignment(unittest.TestCase):
    def test_lookahead_merge(self):
        # lengths 3 (ref), 4 (x), 2 (z): the median-length chain, ref, is the alignment reference
        vec = {"r1": [1, 1, 0, 0], "r2": [0, 0, 1, 0], "r3": [0, 0, 0, 1],
               "x1a": [1, 0, 0, 0], "x1b": [0, 1, 0, 0], "x1a\n\nx1b": [1, 1, 0, 0], "x2": [0, 0, 1, 0],
               "x2\n\nx3": [0, 0, 1, 1], "x3": [0, 0, 0, 1],
               "z1": [1, 1, 0, 0], "z2": [0, 0, 1, 0], "z1\n\nz2": [1, 1, 1, 0]}
        ref = [{"text": t, "score": 8} for t in ("r1", "r2", "r3")]
        x = [{"text": t, "score": s} for t, s in (("x1a", 6), ("x1b", 8), ("x2", 9), ("x3", 9))]
        z = [{"text": t, "score": 8} for t in ("z1", "z2")]
        nodes = align_steps([ref, x, z], table_embed(vec), sim_threshold=0.5, lookahead=2)
        self.assertEqual(nodes[1][0]["src"], [0, 1])  # x1a + x1b match r1 better together -> merged
        self.assertEqual(nodes[1][0]["score"], 7)  # mean of 6 and 8
        self.assertEqual([n["src"] for n in nodes[1]], [[0, 1], [2], [3]])
        self.assertEqual([n["src"] for n in nodes[2]], [[0], [1]])  # z1 alone already matches r1

    def test_parallel_branch_blocks_switch(self):
        vec = {"a1": [1, 0], "a2": [1, 0.1], "b1": [1, 0], "b2": [0, 1]}
        a = [{"text": "a1", "score": 9}, {"text": "a2", "score": 5}]  # reference (ties sort by index)
        b = [{"text": "b1", "score": 8}, {"text": "b2", "score": 10}]
        nodes = align_steps([a, b], table_embed(vec), sim_threshold=0.9, lookahead=1)
        self.assertFalse(nodes[1][1]["aligned"])  # b2 does not match a2 -> parallel branch
        path, _ = viterbi(nodes, lam=0.7)
        # a1 -> b2 would score highest (0.9 + 0.7 + 0.3 log 0.5 = 1.39) but switching into an unaligned
        # node is not allowed, so the best path stays in chain b (0.8 + 0.7 + 0.3 log 0.5 = 1.29).
        self.assertEqual([n["chain"] for n in path], [1, 1])

    def test_answer_node_ends_chain(self):
        vec = {"s": [1, 0], "Final answer: 1": [0, 1], "t": [1, 0], "u": [1, 0.1], "Final answer: 2": [0, 1]}
        a = [{"text": "s", "score": 9}, {"text": "Final answer: 1", "score": 9, "is_answer": True}]
        b = [{"text": "t", "score": 9}, {"text": "u", "score": 9},
             {"text": "Final answer: 2", "score": 9, "is_answer": True}]
        res = thinking_path([a, b], table_embed(vec), lookahead=1)
        answers = [n for n in res["path"] if n["is_answer"]]
        self.assertEqual(len(answers), 1)
        self.assertTrue(res["path"][-1]["is_answer"])


if __name__ == "__main__":
    unittest.main()
