"""Table 2, text: every rule on the 15-task library, each task held out in turn, averaged over the four models.

Gain over random (accuracy points), NDCG, weighted Kendall's tau and regret@1, with paired sign-flip tests of the
switch against every baseline."""
import numpy as np
from common import BASELINE_NAME, CUTOFF, DESCRIPTION_SIM, LABEL_JACCARD, LABEL_OVERLAP, LENGTH, SIZE, TEXT_MODELS, gsgm

KEYS = ("gain", "ndcg", "wtau", "regret")


def rules(m, A):
    B = gsgm.load_text_baselines(BASELINE_NAME.get(m, m))
    col = lambda M: (lambda j: M[:, j])
    vec = lambda v: (lambda j: v)
    R = {"Records (ours)": lambda j: gsgm.records(A, j)[0],
         "Switch + label overlap (ours)": lambda j: gsgm.switch(A, j, LABEL_OVERLAP, CUTOFF[m])[0],
         "Switch + LESS-style (ours)": lambda j: gsgm.switch(A, j, B["LESS-style"], CUTOFF[m])[0],
         "Largest": vec(SIZE), "Longest": vec(LENGTH),
         "Label overlap": col(LABEL_JACCARD), "Description similarity": col(DESCRIPTION_SIM)}
    for k, v in B.items():
        R[k] = vec(v) if v.ndim == 1 else col(v)
    return R


res = {}
for m in TEXT_MODELS:
    A = gsgm.load_text_run(m)["A"]
    for name, f in rules(m, A).items():
        rows = []
        for j in range(15):
            c = [i for i in range(15) if i != j]
            e = gsgm.evaluate(f(j), A[:, j], c)
            rows.append([e[k] for k in KEYS])
        res.setdefault(name, []).append(np.array(rows))
P = {k: np.mean(v, 0) for k, v in res.items()}            # average over models, per target: 15 x 4
sw = P["Switch + label overlap (ours)"]
print(f"{'rule':32} {'gain':>6} {'NDCG':>6} {'w.tau':>6} {'regret':>7}   p(switch vs rule: gain, NDCG, w.tau)")
for k, v in sorted(P.items(), key=lambda kv: -kv[1][:, 0].mean()):
    p = "" if "ours" in k else "   " + " ".join(f"{gsgm.sign_flip_p(sw[:, i] - v[:, i]):.3f}" for i in range(3))
    print(f"{k:32} {v[:,0].mean():+6.1f} {v[:,1].mean():6.3f} {v[:,2].mean():6.2f} {v[:,3].mean():7.1f}{p}")
