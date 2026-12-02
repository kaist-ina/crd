"""Collaborative Reasoning Distillation (CRD), reimplementation.

Stages (each reads and writes JSONL under cfg["run_dir"]):
  0 data           problems.jsonl
  1 cross_feedback chains.jsonl        (C1, paper Sec. 2.1)
  2 judge          scored.jsonl        (C2, paper Sec. 2.2)
  3 thinking_path  stitched.jsonl      (C3, paper Sec. 2.3)
  4 pairs          pairs_B{budget}.jsonl (C4 + C5 data, paper Sec. 2.4)
  5 train          checkpoints/        (C4 + C5 training, needs torch)
"""

__version__ = "0.1.0"
