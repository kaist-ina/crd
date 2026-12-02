"""Pipeline stages, in order. Each module exposes run(cfg) -> dict (stats, also written to run_dir)."""
from __future__ import annotations

import importlib

ORDER = ["data", "cross_feedback", "verify", "judge", "thinking_path", "pairs", "train"]
_MODULES = {
    "data": "s0_data",
    "cross_feedback": "s1_cross_feedback",
    "verify": "s2_verify",
    "judge": "s3_judge",
    "thinking_path": "s4_thinking_path",
    "pairs": "s5_pairs",
    "train": "s6_train",
}


def get(name: str):
    return importlib.import_module(f"{__name__}.{_MODULES[name]}")
