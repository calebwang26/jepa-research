"""Episodes lost when a square is in view (same square in the goal), per model and pooled, on one card.
usage: square_cost.py  -> every idm-s<k> (standard) and idm-ddrift-s<k> (square-trained) that has both passes.
Pass mark, fixed 2026-12-19 before seeds 1 and 2: pooled standard loss >= 20 net, pooled square-trained within +-10."""
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
E = Path(__file__).resolve().parents[2] / "results/phase3/eval/diag"


def pair(run):
    clean = E / f"xgpu_a10g_{run}/planning_episodes_base.csv"
    sq = E / "ddrift" / ("planning_episodes_matched.csv" if run == "idm-ddrift-s0" else f"planning_episodes_matched_{run}.csv")
    if not (clean.exists() and sq.exists()):
        return None
    c, s = (pd.read_csv(p).iloc[:200].reset_index(drop=True) for p in (clean, sq))
    assert (c.row == s.row).all(), run
    m = c.move_cm > 4; t = m & (c.goal_yaw_change_deg.abs() > 5); k = c.contact_at_start == 1
    G = {"all": m | True, "must": m, "turn": t, "contact, turn": t & k, "contact, no turn": m & ~t & k, "no contact, turn": t & ~k, "no contact, no turn": m & ~t & ~k}
    return c.success.astype(bool), s.success.astype(bool), G


tot = {}
for arm, runs in (("standard", [f"idm-s{i}" for i in range(3)]), ("square-trained", [f"idm-ddrift-s{i}" for i in range(3)])):
    for run in runs:
        if (p := pair(run)) is None:
            print(run, "not both passes yet"); continue
        c, s, G = p; print(run)
        for n, k in G.items():
            w, l = int((s & ~c & k).sum()), int((c & ~s & k).sum())
            a = tot.setdefault((arm, n), [0, 0]); a[0] += w; a[1] += l
            print(f"  {n:20s} n={int(k.sum()):3d} clean {100*c[k].mean():5.1f} square {100*s[k].mean():5.1f}  +{w}/-{l} net {w-l:+d} p {binomtest(w, w+l).pvalue if w+l else 1:.2g}")
print("pooled")
for (arm, n), (w, l) in tot.items():
    print(f"  {arm:15s} {n:20s} +{w}/-{l} net {w-l:+d}")
