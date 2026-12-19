"""Does training with squares trade yaw for position in the dreams of the model's OWN plans? Rule fixed 2026-12-19, before the recordings of idm s0-s2 and
idm-ddrift s1-s2 were made (hypothesis formed on seed 0 with the reader's reading as reference): on FIRST plans, all 394 I22 dev rows, imagined (own clean
reader on zhat, step 5) against TRUE position. SUPPORTED: idm-ddrift lower than the idm seed of the same number in all three pairs AND the per-seed difference,
mean +- 95% t-interval, excludes zero. NOT SUPPORTED: any pair level or worse. Otherwise (all lower, interval touches zero): NOT SETTLED. Yaw: expected worse in
all three. By-product: episodes solved on the dev rows, per seed pair (a second estimate of the size of the gain; the verdict stays on the 200 rows).
    own_plan_dreams.py REC_DIR NOTES_DIR OUT.json        REC_DIR/<run>/record_g1.npz, format 2 (true labels)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jepa_research.evaluation import StateReader, yaw_gap_deg  # noqa: E402


def run(d, n):
    f = d["plan"] == 0; read = StateReader(n["clean"].astype(float), n["cube_pos"], n["cube_yaw"]); cm = lambda a, b: 100 * np.linalg.norm(a - b, axis=-1)  # noqa: E731
    (p, y), (q, v) = read(d["zhat"][f][:, -1].astype(float)), read(d["z"][f][:, -1].astype(float)); tp, ty, t0 = d["label_cube_pos"][f][:, -1], d["label_cube_yaw"][f][:, -1], d["label_cube_yaw"][f][:, 0]
    return {"position vs truth, cm": cm(p, tp), "yaw vs truth, deg": yaw_gap_deg(y, ty), "position vs reader, cm": cm(p, q), "yaw vs reader, deg": yaw_gap_deg(y, v),
            "reader on the real note, cm": cm(q, tp), "reader on the real note, deg": yaw_gap_deg(v, ty), "true turn, deg": yaw_gap_deg(ty, t0), "true move, cm": cm(tp, d["label_cube_pos"][f][:, 0]),
            "solved, %": 100.0 * (d["success_step"][f] > 0)}, d["row"][f]


def main():
    rec, notes, out = map(Path, sys.argv[1:4]); R, res = {}, {}
    for s in (0, 1, 2):
        for a in ("idm", "idm-ddrift"):
            d = dict(np.load(rec / f"{a}-s{s}" / "record_g1.npz"))
            if "label_cube_pos" not in d:
                sys.exit(f"{a}-s{s}: a record without true labels")
            R[a, s] = run(d, dict(np.load(notes / f"cube-sigreg-{a}-s{s}.npz")))
        assert (R["idm", s][1] == R["idm-ddrift", s][1]).all(), f"s{s}: other rows"
    for k in R["idm", 0][0]:
        a, b = ([float(R[x, s][0][k].mean()) for s in (0, 1, 2)] for x in ("idm-ddrift", "idm")); D = np.subtract(a, b); h = float(tdist.ppf(.975, 2) * D.std(ddof=1) / np.sqrt(3))
        res[k] = {"idm-ddrift": a, "idm": b, "difference": D.tolist(), "mean": float(D.mean()), "half-width": h}
        print(f"{k:32s} idm-ddrift {a[0]:6.2f} {a[1]:6.2f} {a[2]:6.2f}   idm {b[0]:6.2f} {b[1]:6.2f} {b[2]:6.2f}   diff {D[0]:+.2f} {D[1]:+.2f} {D[2]:+.2f}   {D.mean():+.2f} ± {h:.2f}")
    r = res["position vs truth, cm"]; low = all(x < 0 for x in r["difference"]); clear = r["mean"] + r["half-width"] < 0
    res["verdict"] = "SUPPORTED" if low and clear else "NOT SETTLED" if low else "NOT SUPPORTED"
    res["yaw worse in all three"] = all(x > 0 for x in res["yaw vs truth, deg"]["difference"])
    w, l = (sum(int(((R[x, s][0]["solved, %"] > 0) & (R[y, s][0]["solved, %"] == 0)).sum()) for s in (0, 1, 2)) for x, y in (("idm-ddrift", "idm"), ("idm", "idm-ddrift")))
    res["solved, paired"] = {"won": w, "lost": l, "p": float(binomtest(w, w + l).pvalue) if w + l else 1.0}
    print(f"position verdict: {res['verdict']}; yaw worse in all three: {res['yaw worse in all three']}; solved on the dev rows, pooled +{w}/-{l} p {res['solved, paired']['p']:.3g}")
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
