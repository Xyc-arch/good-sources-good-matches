"""Table 1: split of ranking variation into general, mutual and directional parts, and the source share (all 15 tasks)."""
from common import TEXT_MODELS, gsgm

print(f"{'model':12} {'general':>8} {'mutual':>8} {'direct.':>8} {'share':>8}")
for m in TEXT_MODELS:
    A = gsgm.load_text_run(m)["A"]
    Q = gsgm.percentiles(A)
    p = gsgm.split(Q)
    print(f"{m:12} {100*p['general_share']:8.1f} {100*p['mutual_share']:8.1f} {100*p['directional_share']:8.1f} {100*gsgm.source_share(Q):8.1f}")
