"""Own-plan dreams on the 394 dev rows: practised model, its control and the unpractised model of each seed. Descriptive, no rule (asked for on 2026-12-19,
before any of the practised recordings was finished). First plans, imagined end of the plan against the simulator's truth, read by the seed's own clean reader
(practice trains only the predictor, so the three models of a seed share their notes). Each model is measured on its OWN plans: the movements differ.
    own_plan_practice.py REC_DIR NOTES_DIR OUT.json [idm|idm-ddrift] [51]"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

from own_plan_dreams import run

rec, notes, out = map(Path, sys.argv[1:4]); fam = sys.argv[4] if len(sys.argv) > 4 else "idm"; k = sys.argv[5] if len(sys.argv) > 5 else "51"  # noqa: E702
ARMS = {"practised": f"-practice{k}", "control": f"-practice{k}0", "unpractised": ""}
R, res = {}, {}
for s in (0, 1, 2):
    n = dict(np.load(notes / f"cube-sigreg-{fam}-s{s}.npz"))
    for a, x in ARMS.items():
        p = rec / f"{fam}-s{s}{x}" / "record_g1.npz"
        if p.exists():
            R[a, s], rows = run(dict(np.load(p)), n); e = R[a, s]["position vs truth, cm"]  # noqa: E702
            R[a, s] |= {"position off by more than 4 cm, %": 100.0 * (e > 4), "position vs truth, median cm": e, "rows": rows}
S = [s for s in (0, 1, 2) if all((a, s) in R for a in ARMS)]
print(f"{fam}: seeds with all three models: {S}")
for s in S:
    assert all((R[a, s]["rows"] == R["unpractised", s]["rows"]).all() for a in ARMS), f"s{s}: other rows"
for m in (R["unpractised", S[0]] if S else {}):
    if m == "rows":
        continue
    f = np.median if "median" in m else np.mean; v = {a: [float(f(R[a, s][m])) for s in S] for a in ARMS}; res[m] = dict(v)  # noqa: E702
    line = "   ".join(f"{a} " + " ".join(f"{x:6.2f}" for x in v[a]) for a in ARMS)
    for b in ("control", "unpractised"):
        D = np.subtract(v["practised"], v[b]); h = float(tdist.ppf(.975, len(D) - 1) * D.std(ddof=1) / len(D) ** .5) if len(D) > 1 else float("nan")
        res[m][f"practised - {b}"] = {"per seed": D.tolist(), "mean": float(D.mean()), "half-width": h}; line += f"   vs {b} {D.mean():+.2f} ± {h:.2f}"  # noqa: E702
    print(f"{m:34s} {line}")
out.write_text(json.dumps({"seeds": S, **res}, indent=1))
