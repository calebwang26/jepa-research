"""Expert-clip drift read two ways (dreams started from 3 real notes, the fixed rule, or from 1, as the planner starts) and against two
references (the reader's own reading of the real frame, the fixed rule; or the simulator's truth). Same clips, clean frames.
    one_note.py DIR_3NOTES DIR_1NOTE NOTES OUT run [run ...]        (dream_offset.py dream's folders; ddrift_notes.py encode's)
TRUTH=FILE.npz in the environment: true labels of the same clips, for dream files written without them (checked against their episodes)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jepa_research.evaluation import StateReader, yaw_gap_deg  # noqa: E402

three, one, notes, out = map(Path, sys.argv[1:5])
cm = lambda a, b: 100 * np.linalg.norm(a - b, axis=-1).mean()  # noqa: E731
res, truth = {}, None
for r in sys.argv[5:]:
    n = dict(np.load(notes / f"cube-sigreg-{r}.npz"))
    D = {c: dict(np.load(d / f"cube-sigreg-{r}.npz")) for c, d in (("3 notes", three), ("1 note", one))}
    t = D["1 note"]
    if "true_pos" not in t:
        x = np.load(os.environ["TRUTH"]); assert (x["episode"] == t["episode"]).all(), f"{r}: TRUTH holds other clips"  # noqa: E702
        t |= {k: x[k] for k in ("true_pos", "true_yaw")}
    truth = truth or (t["true_pos"], t["true_yaw"].reshape(len(t["true_yaw"]), -1), t["episode"])
    assert np.allclose(D["3 notes"]["real"], t["real"], atol=1e-3) and (t["episode"] == truth[2]).all(), f"{r}: other clips"
    o = res[r] = {}
    for w in ("clean", "square"):
        read = StateReader(n[w].astype(float), n["cube_pos"], n["cube_yaw"])
        for c, d in D.items():
            for k in (5, 10):
                (p, y), (q, v) = read(d["pred"][:, k - 1].astype(float)), read(d["real"][:, k - 1].astype(float))
                tp, ty = truth[0][:, k - 1].reshape(-1, 3), truth[1][:, k - 1]
                o[f"{w} reader, {c}, step {k}"] = {"yaw vs own reading": float(yaw_gap_deg(y, v).mean()), "yaw vs truth": float(yaw_gap_deg(y, ty).mean()),
                    "yaw: reader on the real frame vs truth": float(yaw_gap_deg(v, ty).mean()), "cm vs own reading": float(cm(p, q)), "cm vs truth": float(cm(p, tp))}
out.write_text(json.dumps(res, indent=1))
R = list(res)
print(f"{'':68s}" + "".join(f"{r:>15s}" for r in R))
for h in res[R[0]]:
    for m in res[R[0]][h]:
        print(f"{h + ': ' + m:68s}" + "".join(f"{res[r][h][m]:15.2f}" for r in R))
