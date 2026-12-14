"""Evaluation of a ranking of candidate datasets for one target, and the paired test used in the paper."""
from __future__ import annotations

import numpy as np
from scipy.stats import weightedtau


def evaluate(scores: np.ndarray, accuracy: np.ndarray, candidates: list[int]) -> dict:
    """Gain over random of the first pick, NDCG (relevance = target accuracy), weighted Kendall's tau, regret@1 (%).

    ``scores`` and ``accuracy`` are indexed by task; only ``candidates`` are ranked."""
    c = list(candidates)
    sc = np.array([scores[i] for i in c], float)
    a = np.array([accuracy[i] for i in c], float)
    order = sorted(range(len(c)), key=lambda x: -sc[x])          # stable: ties keep index order
    disc = 1 / np.log2(np.arange(2, len(c) + 2))
    ndcg = float((a[order] * disc).sum() / (np.sort(a)[::-1] * disc).sum())
    wt = weightedtau(sc, a)[0]
    return {"gain": float(a[order[0]] - a.mean()), "ndcg": ndcg, "wtau": float(np.nan_to_num(wt)),
            "regret": float(100 * (a.max() - a[order[0]]) / a.max())}


def sign_flip_p(diff, n: int = 20000, seed: int = 0) -> float:
    """Two-sided paired sign-flip test of mean(diff) = 0 over targets."""
    d = np.asarray(diff, float)
    s = np.random.default_rng(seed).choice([-1, 1], size=(n, len(d)))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())
