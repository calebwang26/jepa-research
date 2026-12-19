"""Can the model tell, at planning time, which plans to distrust? idm-s0 record (practice rows) + its ordinary 600-row csv."""
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
d = np.load(os.path.expanduser("~/jepa-eval-logs/i22/idm-s0/record_g1.npz"), allow_pickle=True)
c = pd.read_csv("/Users/calebwang/GitHub/jepa-research-train/results/phase3/eval/cube-sigreg-idm-s0/planning_episodes.csv").set_index("row")
sq = lambda a, b: ((a.astype(float) - b.astype(float)) ** 2).sum(-1)
pv = np.unique(d["plan"]); one = d["plan"] == pv[0]; _t = np.where(one, 25, 50); arrives = (d["success_step"] > 0) & (d["success_step"] <= _t)
t = pd.DataFrame({k: d[k] for k in ("row", "plan", "arrived_before", "cut_short", "success_step")}); t["cut_short"] = arrives  # arrives by the plan's last step, inclusive
t["err"] = sq(d["zhat"][:, 4], d["z"][:, 4]); t["imagined_move"] = sq(d["zhat"][:, 4], d["z0"]); t["pred_end_cost"] = sq(d["zhat"][:, 4], d["zg"])
t["start_goal"] = sq(d["z0"], d["zg"]); t["gap1"] = sq(d["zhat"][:, 0], d["z"][:, 0])
path = np.concatenate([d["z0"][:, None], d["zhat"]], 1); t["imagined_path"] = sum(np.sqrt(sq(path[:, j + 1], path[:, j])) for j in range(5))
p = t[one].set_index("row").join(c, how="inner", rsuffix="_csv"); print("plan-1 rows joined:", len(p), "| same first plan? predicted cost agrees:", np.allclose(p.pred_end_cost_csv if 0 else p.pred_end_cost, p.cost_cem, rtol=1e-2), "| success agrees:", ((p.success_step > 0) == p.success.astype(bool)).mean())
def auc(x, y):
    r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1; return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan
def ci(x, y, n=1000):
    g = np.random.default_rng(0); v = [auc(x[i], y[i]) for i in (g.integers(0, len(x), len(x)) for _ in range(n))]; return np.nanpercentile(v, [2.5, 97.5])
res = {}
def table(f, name, sig):
    fail = ~f["cut_short"].values; print(f"\n{name}: n={len(f)}, plan does not arrive {fail.sum()}"); print(f"{'signal':16s} rank r with dream error | AUC for 'does not arrive' (95% CI)")
    for s in sig:
        x = f[s].values.astype(float); ok = np.isfinite(x); a = auc(x[ok], fail[ok]); l, h = ci(x[ok], fail[ok]); r = spearmanr(x[ok], f["err"].values[ok])
        res[f"{name}/{s}"] = {"n": int(ok.sum()), "spearman": float(r[0]), "auc": float(a), "ci": [float(l), float(h)]}; print(f"{s:16s} {r[0]:+.2f} (p {r[1]:.1g})            | {a:.2f} ({l:.2f}-{h:.2f})")
S = ["ood_cem", "ood_cem_q99frac", "imagined_move", "imagined_path", "pred_end_cost", "start_goal"]
table(p, "plan 1, all", S + ["gap1"]); table(p[p.move_cm > 4], "plan 1, must-move", S + ["ood_expert", "move_cm", "goal_yaw_change_deg", "gap1"])
q = p[(p.move_cm > 4)]; print("\nmust-move no-contact start / contact start: fail rate", q.groupby("contact_at_start").apply(lambda g: f"{(~g.cut_short).mean():.2f} (n={len(g)})").to_dict())
f = c[(c.success == 0)]; m = c[c.move_cm > 4]
print(f"\n600-row pass: {len(f)} failures (of {len(m)} must-move). final distance within 1 cm of the start distance (cube probably never moved): {(abs(f.final_dist_cm - f.move_cm) < 1).sum()}; closer by >1: {(f.final_dist_cm < f.move_cm - 1).sum()}; farther by >1: {(f.final_dist_cm > f.move_cm + 1).sum()}")
print("by contact at start:", {k: (len(g), int((abs(g.final_dist_cm - g.move_cm) < 1).sum())) for k, g in f.groupby("contact_at_start")}, "lifted at start:", {k: len(g) for k, g in f.groupby("lifted_at_start")})
json.dump(res, open(os.path.expanduser("~/jepa-eval-logs/i22/idm-s0/signals.json"), "w"), indent=1)
