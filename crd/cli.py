"""Command line.

  python -m crd.cli run --config configs/smoke.yaml                 # stages data..pairs (no training)
  python -m crd.cli run --config configs/default.yaml --stages data,cross_feedback
  python -m crd.cli judge --config configs/default.yaml --set judging.concurrency=128
  accelerate launch -m crd.cli train --config configs/default.yaml

Every stage resumes: finished units already in its output file are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from . import stages
from .config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="crd", description="CRD pipeline")
    ap.add_argument("command", choices=stages.ORDER + ["run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set thinking_path.lambda=0.5")
    ap.add_argument("--stages", default=",".join(s for s in stages.ORDER if s != "train"),
                    help="comma-separated stages for `run` (default: all but train)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)

    names = [s.strip() for s in args.stages.split(",")] if args.command == "run" else [args.command]
    unknown = [n for n in names if n not in stages.ORDER]
    if unknown:
        ap.error(f"unknown stage(s): {unknown}; choose from {stages.ORDER}")

    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    for name in names:
        t0 = time.time()
        print(f"== stage {name}", file=sys.stderr)
        result = stages.get(name).run(cfg)
        print(json.dumps({"stage": name, "seconds": round(time.time() - t0, 1), "stats": result},
                         ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
