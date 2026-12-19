"""Success = cube within 4 cm of the goal; the angle is never checked. So: how well does the cube end up TURNED? Paired on the 200 rows.
    final_yaw.py [BASE ARM] (default idm idm-ddrift)      pose15 = success and final yaw within 15 degrees of the goal's"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as tdist

E = Path(__file__).resolve().parents[2] / "results/phase3/eval"
base, arm = sys.argv[1:3] if len(sys.argv) > 2 else ("idm", "idm-ddrift")


def load(run):
    for p in (E / f"diag/xgpu_a10g_{run}/planning_episodes_base.csv", E / f"cube-sigreg-{run}/planning_episodes.csv"):
        if p.exists():
            return pd.read_csv(p).iloc[:200].reset_index(drop=True)


out, rng = {}, np.random.default_rng(0)
for g in ("turn", "must", "all"):
    pool, D = [], {"yaw": [], "pose15": [], "success": []}
    for s in (0, 1, 2):
        a, b = load(f"{arm}-s{s}"), load(f"{base}-s{s}")
        if a is None or b is None:
            print(f"s{s}: missing"); continue
        assert (a["row"] == b["row"]).all(); must = a.move_cm > 4; m = {"turn": must & (a.goal_yaw_change_deg.abs() > 5), "must": must, "all": must | True}[g]; a, b = a[m], b[m]
        assert a.final_yaw_err_deg.notna().all() and b.final_yaw_err_deg.notna().all()
        pa, pb = (((d.success == 1) & (d.final_yaw_err_deg <= 15)).to_numpy() for d in (a, b)); pool.append((pa, pb)); dy = (a.final_yaw_err_deg - b.final_yaw_err_deg).to_numpy()
        both = ((a.success == 1) & (b.success == 1)).to_numpy(); v = lambda d: f"{d.final_yaw_err_deg.mean():5.1f} (median {d.final_yaw_err_deg.median():4.1f})"  # noqa: E731
        D["yaw"].append(dy.mean()); D["pose15"].append(100 * (pa.mean() - pb.mean())); D["success"].append(100 * (a.success.mean() - b.success.mean()))
        print(f"{g:5s}s{s} n {len(a):3d}  final yaw error {arm} {v(a)}, {base} {v(b)}, diff {dy.mean():+.1f}; where both succeed (n {both.sum()}) {dy[both].mean():+.1f}; untouched cube {a.goal_yaw_change_deg.abs().mean():.1f};  "
              f"pose15 {100 * pa.mean():.1f} vs {100 * pb.mean():.1f} (+{(pa & ~pb).sum()}/-{(pb & ~pa).sum()});  success {100 * a.success.mean():.1f} vs {100 * b.success.mean():.1f}")
    w, l = sum((x & ~y).sum() for x, y in pool), sum((y & ~x).sum() for x, y in pool); k = len(pool); out[g] = {"seeds": k, "pose15 wins": int(w), "losses": int(l), "p": float(binomtest(int(w), int(w + l)).pvalue)} | {n: list(map(float, v)) for n, v in D.items()}
    ci = lambda v: f"{np.mean(v):+.1f} ± {tdist.ppf(.975, k - 1) * np.std(v, ddof=1) / np.sqrt(k):.1f}" if k > 1 else "-"  # noqa: E731
    print(f"{g:5s}over {k} seeds: final yaw error {ci(D['yaw'])} deg; pose15 {ci(D['pose15'])} points, pooled +{w}/-{l} p {out[g]['p']:.3g}; success {ci(D['success'])} points\n")
(E / f"diag/ddrift/final_yaw_{base}_{arm}.json").write_text(json.dumps(out, indent=1))
