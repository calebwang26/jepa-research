"""Which part of the moving square matters? idm-dflicker-s0 (new place and colour each frame) and idm-dfixed-s0 (still square) against idm-s0 (no square) and
idm-ddrift-s0 (smoothly moving), paired on the 200 rows, seed 0 only, all on an A10G.    mechanism.py"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pass_mark import E, groups, load  # noqa: E402

for new in ("idm-dflicker-s0", "idm-dfixed-s0"):
    p = E / f"cube-sigreg-{new}/planning_episodes.csv"
    if not p.exists():
        print(f"{new}: not scored yet"); continue  # noqa: E702
    x = pd.read_csv(p).iloc[:200].reset_index(drop=True); pose = lambda d: (d.success == 1) & (d.final_yaw_err_deg <= 15)  # noqa: E731, E702
    for ref in ("idm-s0", "idm-ddrift-s0"):
        b = load(ref); assert (b.row == x.row).all(); X, B = x.success.astype(bool), b.success.astype(bool); print(f"{new} against {ref}")  # noqa: E702
        for n, k in groups(b).items():
            w, l = int((X & ~B & k).sum()), int((B & ~X & k).sum()); print(f"  {n:20s} n {int(k.sum()):3d}  {100 * X[k].mean():5.1f} against {100 * B[k].mean():5.1f}  +{w}/-{l}  p {binomtest(w, w + l).pvalue if w + l else 1:.2g}"
                  + (f"   pose15 {100 * pose(x)[k].mean():.1f} against {100 * pose(b)[k].mean():.1f}" if n in ("all", "turn") else ""))
