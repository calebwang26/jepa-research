"""I23: does the loosened grasp cost planning? M_k against control k on the rows that start in contact, paired.
Fixed by the master before round 2 was scored: "cost shown" = losses exceed wins with exact two-sided sign test p < 0.05;
"warning" = net -4 or worse. Contact rows = cube must move (> 4 cm) and the hand touches it at the start (82 of the 200).
usage: contact_cost.py [idm-s0 ...]"""
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest

E = Path("results/phase3/eval/diag")
def load(n):
    return pd.read_csv(E / f"xgpu_a10g_{n}" / "planning_episodes_base.csv").iloc[:200]
def there(n):
    return (E / f"xgpu_a10g_{n}" / "planning_episodes_base.csv").exists()

for m in sys.argv[1:] or ["idm-s0"]:
    for k in (1, 2, 3, 51, 52):
        a, b = f"{m}-practice{k}", f"{m}-practice{k}0"
        if not (there(a) and there(b)):
            print(f"{a} against {b}: not scored yet"); continue
        x, y = load(a), load(b)
        key = [c for c in ("episode", "start") if c in x and c in y]
        assert len(x) == len(y) == 200 and all((x[c].values == y[c].values).all() for c in key), "rows differ"
        r = (x.move_cm > 4) & (x.contact_at_start == 1); s, t = x.success.astype(bool), y.success.astype(bool)
        w, l = int((s & ~t & r).sum()), int((~s & t & r).sum()); p = binomtest(w, w + l).pvalue if w + l else 1.0
        v = "COST SHOWN" if l > w and p < .05 else "WARNING" if w - l <= -4 else "no cost seen"
        print(f"{a} against {b}: contact rows n {int(r.sum())}, {100*s[r].mean():.1f} against {100*t[r].mean():.1f}, +{w}/-{l}, net {w-l:+d}, p {p:.2g}: {v}")
