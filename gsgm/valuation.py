"""Records, the switch and label overlap: valuing datasets for an incoming target (Algorithm 2 of the paper)."""
from __future__ import annotations

import numpy as np

from .decomposition import general_value, percentiles, source_share


def records(A: np.ndarray, target: int, past: list[int] | None = None) -> tuple[np.ndarray, float]:
    """General values and source share computed on past tasks only.

    The incoming ``target`` is removed as both source and target, and percentiles are recomputed on the rest,
    so the result uses no data from the target. Returns (scores for every task index, share); the target's
    own score is NaN."""
    n = A.shape[0]
    past = [i for i in (range(n) if past is None else past) if i != target]
    Q = percentiles(A, past)
    s = general_value(Q)
    s[[i for i in range(n) if i not in past]] = np.nan
    return s, source_share(Q, past)


def label_overlap(labels: list[set], descriptions_similarity: np.ndarray | None = None) -> np.ndarray:
    """Jaccard similarity of label sets, rows = candidate source, cols = target.

    Ties are broken by task-description similarity when given (weight 1e-3, as in the paper)."""
    L = [set(x.lower() for x in s) for s in labels]
    S = np.array([[len(a & b) / len(a | b) for b in L] for a in L])
    if descriptions_similarity is not None:
        S = S + 1e-3 * np.asarray(descriptions_similarity)
    return S


def switch(A: np.ndarray, target: int, fallback: np.ndarray, cutoff: float = 0.24,
           past: list[int] | None = None) -> tuple[np.ndarray, str]:
    """Rank by records if the source share on past tasks reaches ``cutoff``, otherwise by ``fallback[:, target]``.

    ``fallback`` is any target-specific score matrix (rows = source, cols = target), e.g. label overlap or
    LESS-style. Returns (scores, which rule was used)."""
    s, eta = records(A, target, past)
    if eta >= cutoff:
        return s, "records"
    f = np.asarray(fallback, float)[:, target].copy()
    f[target] = np.nan
    return f, "fallback"


def pick(scores: np.ndarray, candidates: list[int]) -> int:
    """The candidate with the highest score (ties keep index order, as in the paper's tables)."""
    return max(candidates, key=lambda i: (scores[i], -i))
