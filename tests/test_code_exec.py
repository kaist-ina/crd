import unittest

from crd.verify import check_chain
from crd.verify.code_exec import run_tests

SUM = "a, b = map(int, input().split())\nprint(a + b)"


class TestCodeExec(unittest.TestCase):
    def test_stdin_pass_fail(self):
        tests = {"inputs": ["1 2\n", "5 5\n"], "outputs": ["3\n", "10\n"]}
        self.assertTrue(run_tests(SUM, tests)["all_passed"])
        r = run_tests(SUM.replace("a + b", "a - b"), tests)
        self.assertEqual((r["passed"], r["all_passed"]), (0, False))

    def test_fn_name(self):
        code = "def add(a, b):\n    return a + b"
        tests = {"fn_name": "add", "inputs": [[1, 2], [3, 4]], "outputs": [[3], 7]}
        self.assertTrue(run_tests(code, tests)["all_passed"])

    def test_class_solution(self):
        code = "class Solution:\n    def twice(self, x):\n        return 2 * x"
        self.assertTrue(run_tests(code, {"fn_name": "twice", "inputs": [[4]], "outputs": [8]})["all_passed"])

    def test_timeout_and_crash(self):
        r = run_tests("while True:\n    pass", {"inputs": ["\n"], "outputs": [""]}, timeout_s=1)
        self.assertEqual(r["error"], "timeout")
        r = run_tests("raise ValueError('boom')", {"inputs": ["\n"], "outputs": [""]})
        self.assertIn("ValueError", r["error"])

    def test_check_chain_code(self):
        problem = {"domain": "code", "tests": {"inputs": ["2 3\n"], "outputs": ["5\n"]}}
        ok = check_chain(problem, {"think": "x", "answer": f"```python\n{SUM}\n```"})
        self.assertTrue(ok["correct"])
        self.assertFalse(check_chain(problem, {"think": "x", "answer": "no code"})["correct"])


if __name__ == "__main__":
    unittest.main()
