"""idm-ddrift plans turns better and imagines them worse on expert clips. Two looks, both on cached notes (CPU).
1. own plans: imagined against real cube yaw and position after the FIRST plan (5 steps, run to its end) on the 394 I22 dev rows.
   Main reference = the reader on the real note (both models have it); the simulator's truth only where the record has it (idm-ddrift-s0).
   "real turn" = the reader's change start -> real end; "copy" = error of imagining no change at all. Reader: ridge on the run's own clean notes.
2. cost: squared note distance between two clean held-out frames of one episode, regressed on squared state differences. What the planner pays
   per degree and per cm: sqrt(b_yaw / b_pos) = the cm that cost as much as one degree.
    turn_paradox.py I22_DIR NOTES_DIR OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jepa_research.evaluation import StateReader, fold, yaw_gap_deg  # noqa: E402

rec_dir, notes, out = map(Path, sys.argv[1:4])
RUNS = [f"idm-s{s}" for s in (0, 1, 2)] + [f"idm-ddrift-s{s}" for s in (0, 1, 2)]
N = {r: dict(np.load(notes / f"cube-sigreg-{r}.npz")) for r in RUNS}
rng, res = np.random.default_rng(0), {"own plans": {}, "cost": {}}
cm = lambda a, b: 100 * np.linalg.norm(a - b, axis=-1)  # noqa: E731


def boot(x, ep, B=4000):  # mean and 95% interval, resampling episodes; x (n,) or a list of columns
    x = np.atleast_2d(x); u, i = np.unique(ep, return_inverse=True); w = rng.multinomial(len(u), np.ones(len(u)) / len(u), B)[:, i]
    s = w @ x.T / w.sum(1, keepdims=True); return x.mean(1), np.percentile(s, [2.5, 97.5], axis=0)


E, T = {}, None
for r in ("idm-s0", "idm-ddrift-s0"):
    d = np.load(rec_dir / r / "record_g1.npz"); t = pd.read_csv(rec_dir / r / "record_g1_episodes.csv"); f = d["plan"] == 0
    assert (d["row"][f] == t["row"]).all(); assert T is None or (T["row"] == t["row"]).all(); T = t if T is None else T
    n = N[r]; read = StateReader(n["clean"].astype(float), n["cube_pos"], n["cube_yaw"]); (p0, y0), (p, y), (q, v) = (read(a.astype(float)) for a in (d["z0"][f], d["zhat"][f][:, -1], d["z"][f][:, -1]))
    e = E[r] = {"imagined vs real, yaw deg": yaw_gap_deg(y, v), "imagined vs real, cm": cm(p, q), "real turn, deg": yaw_gap_deg(v, y0), "real move, cm": cm(q, p0), "success in episode": t["success"].to_numpy(float)}
    if "label_cube_yaw" in d:
        tp, ty = d["label_cube_pos"][f][:, -1], d["label_cube_yaw"][f][:, -1]
        e |= {"imagined vs truth, yaw deg": yaw_gap_deg(y, ty), "imagined vs truth, cm": cm(p, tp), "reader on real note vs truth, yaw deg": yaw_gap_deg(v, ty), "true turn, deg": yaw_gap_deg(ty, d["label_cube_yaw"][f][:, 0])}
turn = (T["move_cm"] > 4) & (T["goal_yaw_change_deg"].abs() > 5)  # pass_mark.py's turn-needed rows
ep = T["episode"].to_numpy()
for g, m in (("all", turn | True), ("turn", turn), ("no turn", ~turn)):
    m = m.to_numpy(); o = res["own plans"][g] = {"n": int(m.sum())}; print(f"\nown plans, {g}: n {m.sum()}")
    for k in E["idm-ddrift-s0"]:
        line = f"  {k:40s}"
        for r in E:
            if k in E[r]:
                a, c = boot(E[r][k][m], ep[m]); o[f"{r}: {k}"] = [float(a[0]), *map(float, c[:, 0])]; line += f"{r} {a[0]:6.2f} ({c[0, 0]:.2f}-{c[1, 0]:.2f}), median {np.median(E[r][k][m]):5.2f}   "
        if k in E["idm-s0"]:
            a, c = boot((E["idm-ddrift-s0"][k] - E["idm-s0"][k])[m], ep[m]); o[f"difference: {k}"] = [float(a[0]), *map(float, c[:, 0])]; line += f"diff {a[0]:+.2f} ({c[0, 0]:+.2f} to {c[1, 0]:+.2f})"
        print(line)

d = N["idm-s0"]; ep = d["episode"]; i, j = [], []
for e in np.unique(ep):
    k = np.flatnonzero(ep == e); a, b = np.triu_indices(len(k), 1); i.append(k[a]); j.append(k[b])
i, j = np.concatenate(i), np.concatenate(j); obs, yaw = d["obs"], d["cube_yaw"][:, 0]
dy = yaw_gap_deg(yaw[i], yaw[j]); dp = cm(d["cube_pos"][i], d["cube_pos"][j]); hand = 10 * np.linalg.norm(obs[i, 12:15] - obs[j, 12:15], axis=1)  # obs: 1 unit = 10 cm
assert np.allclose(100 * (d["cube_pos"][1:] - d["cube_pos"][:-1]), 10 * np.diff(obs[:, 19:22], axis=0), atol=.05)
ey = np.arctan2(obs[:, 16], obs[:, 15]); hy = np.degrees(fold(ey[i] - ey[j], np.pi)); op = obs[i, 17] - obs[j, 17]; co = obs[i, 18] - obs[j, 18]
X = {"cube yaw (deg)": dy, "cube position (cm)": dp, "hand position (cm)": hand, "hand yaw (deg)": hy, "opening": op, "contact": co}; names = list(X); A = np.column_stack([np.ones(len(i))] + [v ** 2 for v in X.values()])
u, g = np.unique(ep[i], return_inverse=True); W = rng.multinomial(len(u), np.ones(len(u)) / len(u), 1000)
SETS = {"all pairs": dy >= 0, "near pairs: cube within 10 cm": dp <= 10, "as goals are: 25 steps apart": np.abs(j - i) == 5}
for s, m in SETS.items():
    res["cost"][s] = {"pairs": int(m.sum())}; print(f"\ncost, {s}: {m.sum()} pairs")
    for controls, cols in (("with hand terms", range(7)), ("cube only", range(3))):
        C = A[m][:, list(cols)]; XX = np.stack([np.bincount(g[m], C[:, a] * C[:, b], len(u)) for a in range(C.shape[1]) for b in range(C.shape[1])], 1)
        for r in RUNS:
            z = N[r]["clean"].astype(float); assert (N[r]["episode"] == ep).all(); y = ((z[i[m]] - z[j[m]]) ** 2).sum(1)
            XY = np.stack([np.bincount(g[m], C[:, a] * y, len(u)) for a in range(C.shape[1])], 1); sol = lambda w: np.linalg.solve((w @ XX).reshape(C.shape[1], -1), w @ XY)  # noqa: E731
            b = sol(np.ones(len(u))); bs = np.array([sol(w) for w in W]); q = lambda b: np.where(b[..., 2] > 0, np.sqrt(np.maximum(b[..., 1], 0) / np.maximum(b[..., 2], 1e-12)), np.nan)  # noqa: E731
            lo, hi = np.percentile(q(bs), [2.5, 97.5]) if b[2] > 0 else (np.nan, np.nan); r2 = 1 - ((y - C @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            res["cost"][s][f"{r}, {controls}"] = {"cm per degree": float(q(b)), "low": float(lo), "high": float(hi), "r2": float(r2), "b": dict(zip(["const"] + names, map(float, b))), "mean squared distance": float(y.mean())}
            print(f"  {controls:16s}{r:15s} 1 degree costs as much as {q(b):.3f} cm ({lo:.3f}-{hi:.3f})   per deg2 {b[1]:.5f}  per cm2 {b[2]:.5f}  mean d2 {y.mean():.2f}  R2 {r2:.2f}")
out.write_text(json.dumps(res, indent=1))
