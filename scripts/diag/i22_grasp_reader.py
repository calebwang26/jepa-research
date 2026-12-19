"""What did the model imagine? Linear/logistic readers (note -> cube xyz, gripper xyz, gripper contact), fitted on REAL notes of
expert TRAINING episodes, applied to the imagined and the real notes of the recorded plans. Simulator state = labels only."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/scratch/repo-i22/src"); import h5py, hdf5plugin  # noqa
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import jepa_research.evaluation as ev
from jepa_research.data import load_dataset
RUN, REC, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; H5 = "/scratch/cube_single_expert.h5"
cfg = OmegaConf.load(RUN / "config.yaml"); cfg.data.dataset.name = H5; dev = torch.device("cuda")
model, _ = ev.load_model(str(ev.pick_checkpoint(RUN)), dev); model.eval()
d = np.load(REC, allow_pickle=True); val = np.asarray(ev.val_episodes(load_dataset(cfg), cfg))
with h5py.File(H5, "r") as f: n_ep = len(f["ep_len"])
tr = np.setdiff1d(np.arange(n_ep), np.concatenate([val, np.unique(d["episode"])]))
g = np.random.default_rng(0); eps = np.sort(g.choice(tr, 500, replace=False))
cols = ("privileged_block_0_pos", "privileged_block_0_yaw", "proprio_effector_pos", "proprio_gripper_contact", "proprio_gripper_opening")
e = ev.encode_frames_h5(model, H5, eps, 5, int(cfg.img_size), dev, columns=cols)
X = e["z"].astype(float); cube = np.asarray(e[cols[0]]).reshape(len(X), -1)[:, :3] * 100; ee = np.asarray(e[cols[2]]).reshape(len(X), -1)[:, :3] * 100
con = np.asarray(e[cols[3]]).reshape(len(X), -1)[:, 0] > 0.5
test = np.isin(e["episode"], g.choice(eps, 150, replace=False)); sc = StandardScaler().fit(X[~test]); T = lambda z: sc.transform(np.asarray(z, float))
R = RidgeCV(np.logspace(-2, 4, 13)).fit(T(X[~test]), np.c_[cube, ee][~test]); C = LogisticRegression(C=0.1, max_iter=3000).fit(T(X[~test]), con[~test])
P = R.predict(T(X[test])); acc = {"n_test": int(test.sum()), "cube_err_cm_median": float(np.median(np.linalg.norm(P[:, :3] - cube[test], axis=1))),
  "gripper_err_cm_median": float(np.median(np.linalg.norm(P[:, 3:] - ee[test], axis=1))), "contact_auc": float(roc_auc_score(con[test], C.decision_function(T(X[test])))),
  "contact_acc": float((C.predict(T(X[test])) == con[test]).mean()), "contact_base_rate": float(con[test].mean())}
print("[grasp] reader on held-out expert frames:", {k: round(v, 3) for k, v in acc.items()})
pv = np.unique(d["plan"]); p1 = d["plan"] == pv[0]; arr = d["arrived_before"]; cut = (d["success_step"] > 0) & (d["success_step"] <= np.where(p1, 25, 50))  # arrives by the last step, inclusive
# start contact: the true recorded value at the start frame (plan 1 only)
rows = d["row"]; u, inv = np.unique(rows, return_inverse=True)
with h5py.File(H5, "r") as f: c0 = (np.asarray(f[cols[3]][u]).reshape(len(u), -1)[:, 0] > 0.5)[inv]
seq = lambda first, rest: np.concatenate([first[:, None], rest], 1)
Zr, Zi = seq(d["z0"], d["z"]), seq(d["z0"], d["zhat"]); n = len(Zr)
def read(Z): q = R.predict(T(Z.reshape(-1, Z.shape[-1]))).reshape(n, 6, 6); return q[..., :3], q[..., 3:], C.predict_proba(T(Z.reshape(-1, Z.shape[-1])))[:, 1].reshape(n, 6)
(cr, gr, kr), (ci, gi, ki) = read(Zr), read(Zi); gc = R.predict(T(d["zg"]))[:, :3]
L = np.linalg.norm; res = {"reader": acc, "groups": {}}
G = {"plan 1 arrives, contact at start": p1 & cut & c0, "plan 1 arrives, no contact at start": p1 & cut & ~c0, "plan 1 fails, contact at start": p1 & ~cut & c0,
     "plan 1 fails, no contact at start": p1 & ~cut & ~c0, "plan 2, never arrives": ~p1 & ~cut}
for name, m in G.items():
    if not m.any(): continue
    md = lambda v: float(np.median(v[m])); r = {"n": int(m.sum())}
    for tag, cu, gp, k in (("imagined", ci, gi, ki), ("real", cr, gr, kr)):
        r[tag] = {"cube_moved_cm": md(L(cu[:, 5] - cu[:, 0], axis=1)), "cube_to_goal_cm": md(L(cu[:, 5] - gc, axis=1)), "gripper_cube_dist_end_cm": md(L(gp[:, 5] - cu[:, 5], axis=1)),
                  "min_gripper_cube_dist_cm": md(L(gp - cu, axis=2).min(1)), "share_contact_any_block": float((k[m, 1:] > 0.5).any(1).mean()), "share_contact_end": float((k[m, 5] > 0.5).mean()),
                  "share_cube_moved_over_2cm": float((L(cu[m, 5] - cu[m, 0], axis=1) > 2).mean())}
    res["groups"][name] = r; print(f"[grasp] {name} (n={r['n']})")
    for tag in ("imagined", "real"): print(f"[grasp]    {tag:8s}", {k: round(v, 2) for k, v in r[tag].items()})
res["start_contact_reader_auc_on_plan1_z0"] = float(roc_auc_score(c0[p1], C.decision_function(T(d["z0"][p1])))); print("[grasp] contact read from the start note, AUC vs truth:", round(res["start_contact_reader_auc_on_plan1_z0"], 3))
x = C.decision_function(T(d["z0"][p1])); y = ~cut[p1]; print("[grasp] AUC of 'start note says no contact' for plan-1 failure, all:", round(roc_auc_score(y, -x), 3))
# a second, non-linear reader: where the two disagree, neither can be trusted
from sklearn.neural_network import MLPRegressor
Y = np.c_[cube, ee]; ym, ys = Y[~test].mean(0), Y[~test].std(0)
M = MLPRegressor(hidden_layer_sizes=(256,), alpha=1e-2, early_stopping=True, max_iter=200, random_state=0).fit(T(X[~test]), (Y[~test] - ym) / ys)
rd = lambda m, Z: (m.predict(T(Z.reshape(-1, Z.shape[-1]))) * (ys if m is M else 1) + (ym if m is M else 0)).reshape(*Z.shape[:-1], 6)
PM = rd(M, X[test]); acc["mlp_cube_err_cm_median"], acc["mlp_gripper_err_cm_median"] = (float(np.median(np.linalg.norm(PM[:, i:i + 3] - Y[test][:, i:i + 3], axis=1))) for i in (0, 3))
np.savez(OUT.replace(".json", "_readings.npz"), row=rows, plan1=p1, arrives=cut, arrived_before=arr, contact_start=c0,
         real=rd(R, Zr), imag=rd(R, Zi), goal=rd(R, d["zg"]), real_mlp=rd(M, Zr), imag_mlp=rd(M, Zi), goal_mlp=rd(M, d["zg"]))
print("[grasp] mlp reader:", round(acc["mlp_cube_err_cm_median"], 2), round(acc["mlp_gripper_err_cm_median"], 2))
res["auc_no_contact_note_for_failure_all"] = float(roc_auc_score(y, -x)); json.dump(res, open(OUT, "w"), indent=1)
