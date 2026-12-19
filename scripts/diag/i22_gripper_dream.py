"""Is the hand imagined right while the cube is imagined wrong? Uses grasp_readings.npz from i22_grasp_reader.py."""
import os, sys, json, numpy as np, pandas as pd
W = os.path.expanduser("~/jepa-eval-logs/i22/idm-s0/"); d = np.load(W + "grasp_readings.npz"); L = lambda v: np.linalg.norm(v, axis=-1)
c = pd.read_csv("/Users/calebwang/GitHub/jepa-research-train/results/phase3/eval/cube-sigreg-idm-s0/planning_episodes.csv").set_index("row").loc[d["row"]]
p1, ok, c0, mm = d["plan1"], d["arrives"], d["contact_start"], c.move_cm.values > 4
G = {"fails, no contact at start": p1 & ~ok & ~c0, "fails, contact at start": p1 & ~ok & c0, "arrives, all": p1 & ok, "arrives, must-move": p1 & ok & mm, "arrives, must-move, no contact at start": p1 & ok & mm & ~c0}
out = {}
for s in ("", "_mlp"):
    r, i, g = d["real" + s], d["imag" + s], d["goal" + s]; print("\nreader:", s or "linear")
    for n, m in G.items():
        v = {"gripper dream error": L(r[:, 5, 3:] - i[:, 5, 3:]), "real gripper to goal-cube": L(r[:, 5, 3:] - g[:, :3]), "imagined gripper to goal-cube": L(i[:, 5, 3:] - g[:, :3]),
             "real gripper to goal-frame gripper": L(r[:, 5, 3:] - g[:, 3:]), "real gripper travel": L(r[:, 5, 3:] - r[:, 0, 3:]), "cube dream error": L(r[:, 5, :3] - i[:, 5, :3])}
        q = {k: [round(float(x), 1) for x in np.percentile(u[m], [50, 25, 75])] for k, u in v.items()}; q["gripper dream error by block"] = [round(float(np.median(L(r[m, k, 3:] - i[m, k, 3:]))), 1) for k in range(1, 6)]
        out[f"{n}{s}"] = {"n": int(m.sum()), **q}; print(f" {n} (n={m.sum()})"); [print(f"    {k}: {x}") for k, x in q.items()]
# trust check: cube readings against the simulator on failed episodes (their trajectory is the same in ordinary planning)
f = (c.success.values == 0) & ~p1
for s in ("", "_mlp"):
    e = L(d["real" + s][f, 5, :3] - d["goal" + s][f, :3]); t = c.final_dist_cm.values[f]; print(f"cube-to-goal, reader{s or '_linear'} vs simulator, failed episodes n={f.sum()}: median |diff| {np.median(abs(e - t)):.1f} cm, 90% {np.percentile(abs(e - t), 90):.1f}, r {np.corrcoef(e, t)[0, 1]:.2f}")
m = G["fails, no contact at start"]; print("two readers disagree on failed frames (median cm): real gripper", round(float(np.median(L(d["real"][m, 5, 3:] - d["real_mlp"][m, 5, 3:]))), 1), "real cube", round(float(np.median(L(d["real"][m, 5, :3] - d["real_mlp"][m, 5, :3]))), 1), "imagined gripper", round(float(np.median(L(d["imag"][m, 5, 3:] - d["imag_mlp"][m, 5, 3:]))), 1))
json.dump(out, open(W + "gripper_dream.json", "w"), indent=1)
