"""General value, matched value and the source share (Section 3 of the paper).

All functions take a transfer matrix ``A`` with ``A[i, j]`` = performance on target task ``j`` of the model
trained on source task ``i`` (higher is better). The diagonal is ignored: a task is never its own source.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def percentiles(A: np.ndarray, tasks: list[int] | None = None) -> np.ndarray:
    """Within-target percentiles Q.

    For every target ``j`` in ``tasks``, the sources ``tasks \\ {j}`` are ranked by ``A[:, j]`` (average ranks for ties)
    and mapped to [0, 1]: 0 = worst source, 1 = best. Entries outside ``tasks`` and the diagonal are NaN.
    """
    A = np.asarray(A, float)
    n = A.shape[0]
    tasks = list(range(n)) if tasks is None else list(tasks)
    Q = np.full((n, n), np.nan)
    for j in tasks:
        src = [i for i in tasks if i != j]
        Q[src, j] = (rankdata(A[src, j]) - 1) / (len(src) - 1)
    return Q


def general_value(Q: np.ndarray) -> np.ndarray:
    """General value s_i: the mean percentile of source i over the targets it was evaluated on.

    On a complete benchmark this is, up to a positive factor and a shift, the HodgeRank score of the
    within-target comparisons (Appendix A of the paper)."""
    return np.nanmean(Q, axis=1)


def matched_value(Q: np.ndarray) -> np.ndarray:
    """Matched value E_ij = Q_ij - s_i, with its symmetric (mutual) and antisymmetric (directional) parts."""
    return Q - general_value(Q)[:, None]


def split(Q: np.ndarray, tasks: list[int] | None = None) -> dict:
    """Exact partition of ranking variation sum_{i!=j} (Q_ij - 1/2)^2 into general, mutual and directional parts.

    Returns the three sums and their shares of the total."""
    n = Q.shape[0]
    tasks = list(range(n)) if tasks is None else list(tasks)
    q = Q[np.ix_(tasks, tasks)]
    s = np.nanmean(q, axis=1)
    E = q - s[:, None]
    E = np.nan_to_num(E)
    M, K = (E + E.T) / 2, (E - E.T) / 2
    off = ~np.eye(len(tasks), dtype=bool)
    parts = {"general": float(((s[:, None] - 0.5) ** 2 * off).sum()),
             "mutual": float((M ** 2 * off).sum()),
             "directional": float((K ** 2 * off).sum())}
    total = float((np.nan_to_num(q - 0.5) ** 2 * off).sum())
    parts["total"] = total
    parts.update({f"{k}_share": v / total for k, v in list(parts.items()) if k != "total"})
    return parts


def source_share(Q: np.ndarray, tasks: list[int] | None = None) -> float:
    """Source share eta_src: the part of transfer asymmetry Delta_ij = Q_ij - Q_ji that general value explains.

    HodgeRank on Delta gives scores a_i = (1/N) sum_j Delta_ij (Proposition 3.1); the share is
    ||G(a)||^2 / ||Delta||^2 over unordered task pairs."""
    n = Q.shape[0]
    tasks = list(range(n)) if tasks is None else list(tasks)
    q = np.nan_to_num(Q[np.ix_(tasks, tasks)])
    D = q - q.T
    a = D.sum(axis=1) / len(tasks)
    iu = np.triu_indices(len(tasks), 1)
    G = (a[:, None] - a[None, :])[iu]
    den = float((D[iu] ** 2).sum())
    return float((G ** 2).sum() / den) if den > 0 else 0.0
