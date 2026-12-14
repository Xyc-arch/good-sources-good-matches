"""Section 4.4: the source share decides the rule (13 runs), the cutoff curve (Figure 3a) and the learning-rate table.

Gains are first-pick accuracy minus the candidate average, with each task held out in turn."""
import numpy as np
from scipy.stats import spearmanr
from common import CUTOFF, LABEL_OVERLAP, SIZE, gsgm
from gsgm.data import text_runs


def per_target(A):
    rec, lab, big, orc, eta = [], [], [], [], []
    for j in range(15):
        c = [i for i in range(15) if i != j]
        a = A[:, j]; rnd = a[c].mean()
        s, e = gsgm.records(A, j)
        rec.append(a[gsgm.pick(s, c)] - rnd); lab.append(a[gsgm.pick(LABEL_OVERLAP[:, j], c)] - rnd)
        big.append(a[gsgm.pick(SIZE, c)] - rnd); orc.append(a[c].max() - rnd); eta.append(e)
    return {k: np.array(v) for k, v in dict(rec=rec, lab=lab, big=big, orc=orc, eta=eta).items()}


runs = {r: per_target(gsgm.load_text_run(*r)["A"]) for r in text_runs()}
cut = lambda r: CUTOFF.get(r[0], 0.24) if (r[1], r[2]) == ("1e-3", 1) else 0.24
print(f"{'run':28} {'share':>6} {'records':>8} {'labels':>7} {'switch':>7}")
for r, d in runs.items():
    sw = np.where(d["eta"] >= cut(r), d["rec"], d["lab"])
    print(f"{r[0]+' lr'+r[1]+' s'+str(r[2]):28} {d['eta'].mean():6.2f} {d['rec'].mean():+8.1f} {d['lab'].mean():+7.1f} {sw.mean():+7.1f}")
sh = [d["eta"].mean() for d in runs.values()]; adv = [d["rec"].mean() - d["lab"].mean() for d in runs.values()]
rho, p = spearmanr(sh, adv)
print(f"\nshare vs (records - label overlap) over {len(runs)} runs: Spearman {rho:.2f} (p = {p:.3f})")

main = [r for r in runs if (r[1], r[2]) == ("1e-3", 1)]
taus = np.round(np.arange(0.05, 0.651, 0.01), 2)
mr = np.mean([runs[r]["rec"].mean() for r in main])
ms = np.array([np.mean([np.where(runs[r]["eta"] >= t, runs[r]["rec"], runs[r]["lab"]).mean() for r in main]) for t in taus]) - mr
i = int(np.argmin(abs(taus - 0.24))); lo = hi = i                    # unbroken range around the chosen cutoff
while lo > 0 and ms[lo - 1] >= -1e-9: lo -= 1
while hi < len(taus) - 1 and ms[hi + 1] >= -1e-9: hi += 1
print(f"cutoff curve (four main models): switch >= records for every cutoff from {taus[lo]:.2f} to {taus[hi]:.2f}")

print(f"\n{'rate':6} {'share':>6} {'largest':>8} {'labels':>7} {'records':>8} {'switch':>7} {'oracle':>7}   (Qwen3-1.7B, mean of 3 seeds)")
for lr in ("1e-3", "5e-4", "2e-4"):
    ds = [runs[r] for r in runs if r[0] == "Qwen3-1.7B" and r[1] == lr]
    m = lambda k: np.mean([d[k].mean() for d in ds])
    sw = np.mean([np.where(d["eta"] >= 0.24, d["rec"], d["lab"]).mean() for d in ds])
    print(f"{lr:6} {100*m('eta'):5.0f}% {m('big'):+8.1f} {m('lab'):+7.1f} {m('rec'):+8.1f} {sw:+7.1f} {m('orc'):+7.1f}")
