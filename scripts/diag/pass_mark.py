"""The pass mark for square-trained against standard models, fixed on 2026-12-19 before seeds 1 and 2 were scored (A10G, the 200 test rows).
    pass_mark.py idm idm-ddrift            judged on all 200 rows
    pass_mark.py none none-ddrift --rows turn      the plain arm's question is the turn-needed rows only
A  seeds 1 and 2 alone (seed 0 picked the arm), each paired with the standard seed of the same number, pooled, exact two-sided sign test.
B  all three seeds: per-seed difference, mean and 95% t-interval.
Confirmed: A has both seeds ahead and p < 0.05, and B excludes zero. Not confirmed (the arm stops): A is net <= 0 or p >= 0.20.
Open: anything between; no claim, seeds 3 and 4 of both arms."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as student

E = Path(__file__).resolve().parents[2] / "results/phase3/eval"
A10G_SCORED = {f"{a}-{m}-s{s}" for a in ("idm", "none") for m in ("ddrift",) for s in (1, 2)}  # scored by the queue on an A10G box


def load(run):
    p = E / f"diag/xgpu_a10g_{run}/planning_episodes_base.csv"
    if not p.exists() and run in A10G_SCORED:
        p = E / f"cube-sigreg-{run}/planning_episodes.csv"
    return pd.read_csv(p).iloc[:200].reset_index(drop=True) if p.exists() else None


def groups(d):
    m = d.move_cm > 4; t = m & (d.goal_yaw_change_deg.abs() > 5); k = d.contact_at_start == 1  # noqa: E702
    return {"all": m | True, "must": m, "turn": t, "contact, turn": t & k, "contact, no turn": m & ~t & k,
            "no contact, turn": t & ~k, "no contact, no turn": m & ~t & ~k}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base"); ap.add_argument("arm"); ap.add_argument("--rows", default="all", choices=("all", "turn"))  # noqa: E702
    a = ap.parse_args()
    diff, wl, tot = {}, {}, {}
    for s in range(3):
        b, x = load(f"{a.base}-s{s}"), load(f"{a.arm}-s{s}")
        if b is None or x is None:
            print(f"seed {s}: not scored yet"); continue  # noqa: E702
        assert (b.row == x.row).all()
        B, X = b.success.astype(bool), x.success.astype(bool)
        print(f"{a.arm}-s{s} against {a.base}-s{s}")
        for n, k in groups(b).items():
            w, l = int((X & ~B & k).sum()), int((B & ~X & k).sum())
            if n == a.rows:
                diff[s], wl[s] = 100 * (X[k].mean() - B[k].mean()), (w, l)
            if s:
                q = tot.setdefault(n, [0, 0]); q[0] += w; q[1] += l  # noqa: E702
            print(f"  {n:20s} n {int(k.sum()):3d}  {100 * X[k].mean():5.1f} against {100 * B[k].mean():5.1f}  +{w}/-{l}  p {binomtest(w, w + l).pvalue if w + l else 1:.2g}")
    if not {1, 2} <= set(wl):
        return print("A and B need seeds 1 and 2")
    print("seeds 1 and 2 pooled: " + "; ".join(f"{n} +{w}/-{l} (p {binomtest(w, w + l).pvalue if w + l else 1:.2g})" for n, (w, l) in tot.items()))
    w, l = (sum(wl[s][i] for s in (1, 2)) for i in (0, 1))
    p = binomtest(w, w + l).pvalue if w + l else 1.0
    print(f"A ({a.rows} rows): seeds 1 and 2 pooled +{w}/-{l}, p {p:.3g}; ahead: " + ", ".join(f"s{s} {'yes' if wl[s][0] > wl[s][1] else 'no'}" for s in (1, 2)))
    v = np.array([diff[s] for s in sorted(diff)])
    h = student.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5
    print(f"B ({a.rows} rows): per seed {v.round(1).tolist()}, mean {v.mean():.1f} +- {h:.1f}")
    if w <= l or p >= .20:
        print("NOT CONFIRMED: the arm stops")
    elif all(wl[s][0] > wl[s][1] for s in (1, 2)) and p < .05 and v.mean() - h > 0 and len(v) == 3:
        print("CONFIRMED")
    else:
        print("OPEN: no claim, seeds 3 and 4 of both arms")


if __name__ == "__main__":
    main()
