"""Config loading: a YAML file, an optional `base:` file it extends, and dotted CLI overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def deep_merge(base: dict, over: dict) -> dict:
    """Dicts merge recursively; lists and scalars in `over` replace those in `base`."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def load_config(path, overrides=()) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = deep_merge(load_config(path.parent / base), cfg)
    for ov in overrides:
        key, sep, raw = ov.partition("=")
        if not sep:
            raise ValueError(f"override must look like key.sub=value, got {ov!r}")
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    cfg.setdefault("run_dir", "runs/default")
    cfg.setdefault("seed", 42)
    return cfg


def run_path(cfg: dict, name: str) -> Path:
    return Path(cfg["run_dir"]) / name
