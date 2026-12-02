"""Stage 6 (C4 + C5 training). Needs a GPU and `pip install 'crd[train]'`.
Run with:  accelerate launch -m crd.cli train --config configs/default.yaml
"""
from __future__ import annotations

from ..config import run_path
from ..io import write_json


def run(cfg: dict) -> dict:
    from ..train.rqo_trainer import train
    report = train(cfg)
    write_json(run_path(cfg, f"stats/train_{cfg['train'].get('objective', 'rqo')}.json"), report)
    return report
