"""Math library (Table 2, math columns, and Appendix C.4): records against every baseline on each model.

28 training sources, 15 targets. For a held-out target, records average each source's within-target percentile over
the other 14 targets; a source never counts for a target of the same name, and is never a candidate for it."""
import numpy as np
from scipy.stats import rankdata
from common import gsgm

BL = gsgm.data.load_math_baselines()


def run(model, seed):
    d = gsgm.load_math_run(model, seed)
    A, src, tg = d["A"], d["sources"], d["targets"]
    cand = lambda j: [i for i, s in enumerate(src) if s != tg[j]]

    def records(j):
        Q = []
        for k in range(len(tg)):
            if k == j:
                continue
            rows = [i for i in cand(j) if src[i] != tg[k]]
            q = np.full(len(src), np.nan)
            q[rows] = (rankdata(A[rows, k]) - 1) / (len(rows) - 1)
            Q.append(q)
        return np.nanmean(np.array(Q), 0)

    fns = {"Records (ours)": records}
    for b in BL:
        fns[b] = (lambda B: lambda j: np.array([B[s][tg[j]] for s in src], float))(BL[b])
    out = {}
    for name, f in fns.items():
        rows = [gsgm.evaluate(f(j), A[:, j], cand(j)) for j in range(len(tg))]
        out[name] = np.array([[r["gain"], r["ndcg"], r["wtau"]] for r in rows])
    return out


if __name__ == "__main__":
    for label, runs in (("Qwen3-1.7B (2 seeds)", [("Qwen3-1.7B", 1), ("Qwen3-1.7B", 2)]), ("Qwen3-0.6B", [("Qwen3-0.6B", 1)]),
                        ("Qwen3-8B", [("Qwen3-8B", 1)]), ("Gemma-2-2B", [("Gemma-2-2B", 1)])):
        rs = [run(*r) for r in runs]
        R = {k: np.mean([r[k] for r in rs], 0) for k in rs[0]}
        r0 = R["Records (ours)"]
        print(f"\n=== {label}\n{'rule':32} {'gain':>6} {'NDCG':>6} {'w.tau':>6}   p(records vs rule: gain, NDCG, w.tau)")
        for k, v in sorted(R.items(), key=lambda kv: -kv[1][:, 2].mean()):
            p = "" if k.startswith("Rec") else "   " + " ".join(f"{gsgm.sign_flip_p(r0[:, i] - v[:, i]):.3f}" for i in range(3))
            print(f"{k[:32]:32} {v[:,0].mean():+6.1f} {v[:,1].mean():6.3f} {v[:,2].mean():6.2f}{p}")
