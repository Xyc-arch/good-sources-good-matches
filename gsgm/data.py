"""Loaders for the released transfer matrices and baseline scores (see data/README.md)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def load_text_tasks() -> dict:
    """Task names, label sets, instructions, training-set sizes and task families of the 15 text tasks."""
    return json.loads((DATA / "text" / "tasks.json").read_text())


def load_text_run(model: str, lr: str = "1e-3", seed: int = 1) -> dict:
    """One text run: ``A`` (15 x 15, rows = source, cols = target, rank-classification accuracy) and ``base``."""
    d = json.loads((DATA / "text" / "runs" / f"{model}_lr{lr}_s{seed}.json").read_text())
    return {"tasks": d["tasks"], "A": np.array(d["accuracy"]["rows=source, cols=target"]), "base": np.array(d["base_accuracy"]),
            "model": d["model"], "lr": d["learning_rate"], "seed": d["seed"]}


def text_runs() -> list[tuple[str, str, int]]:
    """(model, learning rate, seed) of every released text run."""
    out = []
    for f in sorted((DATA / "text" / "runs").glob("*.json")):
        m, lr, s = f.stem.rsplit("_", 2)
        out.append((m, lr[2:], int(s[1:])))
    return out


def load_text_baselines(model: str) -> dict:
    """Baseline scores on the text library: target-free vectors and per-target matrices (rows = source, cols = target).

    ``model`` is one of Qwen3-1.7B, Qwen3-8B, LLaMA, Gemma-2-2B."""
    d = json.loads((DATA / "text" / "baselines" / f"{model}.json").read_text())
    out = {k: np.array(v, float) for k, v in d["target_free"].items()}
    out.update({k: np.array([[np.nan if x is None else x for x in row] for row in v], float) for k, v in d["per_target"].items()})
    return out


def load_math_run(model: str, seed: int = 1) -> dict:
    """One math run: ``A`` (28 sources x 15 targets, accuracy of generated answers), with source and target names."""
    d = json.loads((DATA / "math" / "runs" / f"{model}_s{seed}.json").read_text())
    acc = d["accuracy"]
    sources = sorted(acc)
    targets = list(next(iter(acc.values())).keys())
    return {"sources": sources, "targets": targets, "A": np.array([[acc[s][t] for t in targets] for s in sources]),
            "base": d["base_accuracy"], "model": d["model"], "seed": d["seed"]}


def load_math_baselines() -> dict:
    """Baseline scores on the math library: {baseline: {source: {target: score}}}, higher = better source."""
    return json.loads((DATA / "math" / "baselines.json").read_text())
