"""Near starts under the expert's own actions: does the model still imagine real grasps, or has practice made it deny them?
Frames: held-out expert episodes, open hand 5-10 cm from the cube, not touching; one frame per episode, all that exist up to NMAX.
Truth: the cube lies within 3 cm of the hand 25 steps later. Also the hand closing in place from the same frames (truth: it stays).
Same readers and rollout as i22_gripper_probe.py. usage: near_probe.py RUN OUT"""
import sys, json, numpy as np, torch
sys.path.insert(0, "/scratch/repo-main/src"); import h5py, hdf5plugin  # noqa
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
import jepa_research.evaluation as ev
from jepa_research.data import load_dataset
RUN, OUT = Path(sys.argv[1]), sys.argv[2]; H5 = "/scratch/cube_single_expert.h5"; N, HZ, BL = 200, 5, 5
cfg = OmegaConf.load(RUN / "config.yaml"); cfg.data.dataset.name = H5; dev = torch.device("cuda"); g = np.random.default_rng(0); L = lambda v: np.linalg.norm(v, axis=-1)
model, _ = ev.load_model(str(ev.pick_checkpoint(RUN)), dev); model.eval()
val = np.asarray(ev.val_episodes(load_dataset(cfg), cfg))
with h5py.File(H5, "r") as f:
    act = f["action"][:].astype(np.float64); ee, cube = 100 * f["proprio_effector_pos"][:].astype(float), 100 * f["privileged_block_0_pos"][:].astype(float)
    op, con = f["proprio_gripper_opening"][:, 0], f["proprio_gripper_contact"][:, 0] > .5; ep, ln, off = f["ep_idx"][:], f["ep_len"][:], f["ep_offset"][:]
sc = StandardScaler().fit(act[~np.isnan(act).any(1)])                       # as run_planning does
# readers, fitted on training episodes only
tr = np.setdiff1d(np.arange(len(ln)), val); e = ev.encode_frames_h5(model, H5, np.sort(g.choice(tr, 500, replace=False)), 5, int(cfg.img_size), dev, columns=("privileged_block_0_pos", "proprio_effector_pos", "proprio_gripper_contact"))
sx = StandardScaler().fit(e["z"]); T = lambda z: sx.transform(np.asarray(z, float).reshape(-1, z.shape[-1])); col = lambda k: np.asarray(e[k]).reshape(len(e["z"]), -1)
R = RidgeCV(np.logspace(-2, 4, 13)).fit(T(e["z"]), 100 * np.c_[col("privileged_block_0_pos")[:, :3], col("proprio_effector_pos")[:, :3]]); C = LogisticRegression(C=.1, max_iter=3000).fit(T(e["z"]), col("proprio_gripper_contact")[:, 0] > .5)
read = lambda z: (R.predict(T(z)).reshape(*z.shape[:-1], 6), C.predict_proba(T(z))[:, 1].reshape(z.shape[:-1]))
# the expert's own closing command: median gripper action over 25 steps from the start of closing on the cube
rise = np.where((op[1:] - op[:-1] > .03) & (op[:-1] < .1) & (ep[1:] == ep[:-1]))[0]; rise = rise[(rise + 25 < len(ep))]; rise = rise[ep[rise] == ep[rise + 25]]; rise = rise[np.array([con[t:t + 12].any() for t in rise[:20000]] + [False] * max(0, len(rise) - 20000))]
close = np.nanmedian(np.stack([act[rise + k, 4] for k in range(25)]), 1); dist = L(ee - cube); lo, hi = np.quantile(ee, [.01, .99], axis=0)
hold = float(np.nanmedian(act[(dist > 10) & (op < .1), 4])); cm = 2.15                       # cm of hand motion per unit of summed action (fitted on the data)
print("[probe] closing command, steps 0/2/5/10/20:", close[[0, 2, 5, 10, 20]].round(2), "hold-open command", round(hold, 3), "grasps", len(rise), "opening after closing", np.median(op[rise + 20]).round(2))
def frames(a, b):
    t = np.where(np.isin(ep, val) & (dist >= a) & (dist < b) & (op < .1) & ~con)[0]; t = t[(t - off[ep[t]] + 26 < ln[ep[t]])]; h = (ee - cube)[t, :2]; t = t[L(h) > 3]; u = (ee - cube)[t, :2]; u /= L(u)[:, None]
    end = ee[t, :2] + 10 * u; ok = ((end > lo[:2]) & (end < hi[:2])).all(1); t, u = t[ok], u[ok]
    p = g.permutation(len(t)); t, u = t[p], u[p]; _, first = np.unique(ep[t], return_index=True); first = g.permutation(first)[:N]; return t[first], u[first]
def probe(name, a, b):
    t, u = frames(a, b); n = len(t); base = np.zeros((n, 25, 5)); mv = base.copy(); mv[:, :, :2] = (10 / cm / 25) * u[:, None]
    S = {"1 zero actions": base.copy(), "2 close in place": base.copy(), "3 move away 10 cm, open": mv.copy(), "4 move away 10 cm, closing": mv.copy(), "4b same, closing at full command": mv.copy(), "5 expert actions": np.nan_to_num(np.stack([act[i:i + 25] for i in t]))}
    S["3 move away 10 cm, open"][:, :, 4] = hold; S["2 close in place"][:, :, 4] = close; S["4 move away 10 cm, closing"][:, :, 4] = close; S["4b same, closing at full command"][:, :, 4] = 1.0
    A = np.stack([sc.transform(s.reshape(-1, 5)).reshape(n, HZ, BL * 5) for s in S.values()], 1)
    with h5py.File(H5, "r") as f: px = {k: np.stack([f["pixels"][i + k] for i in t]) for k in (0, 25)}
    z0, z1 = encode(px[0]), encode(px[25]); B, Sn = n, len(S); info = {"pixels": torch.zeros(B, Sn, 1, 1, device=dev)}; keep = model.encode
    object.__setattr__(model, "encode", lambda d: {**d, "emb": z0[:, None]})
    with torch.no_grad(): zh = model.rollout(info, torch.tensor(A, dtype=torch.float32, device=dev))["predicted_emb"].float().cpu().numpy()
    object.__delattr__(model, "encode"); q, k = read(zh); r1, k1 = read(z1.cpu().numpy()); out = {}
    print(f"[probe] {name}: n={n}, hand to cube {np.median(dist[t]):.1f} cm; reader on the real start frames: cube error {np.median(L(read(z0.cpu().numpy())[0][:, :3] - cube[t])):.1f} cm")
    for j, s in enumerate(S):
        c, h = q[:, j, :, :3], q[:, j, :, 3:]; m = L(c[:, -1] - c[:, 0]); o = {"cube moved cm (median, 90%)": [float(np.median(m)), float(np.percentile(m, 90))], "cube moved >3 cm": float((m > 3).mean()), "hand moved cm": float(np.median(L(h[:, -1] - h[:, 0]))), "cube within 3 cm of hand at end": float((L(c[:, -1] - h[:, -1]) < 3).mean()), "contact at end": float((k[:, j, -1] > .5).mean())}
        if s[0] == "5":
            tc, th = cube[t + 25] - cube[t], ee[t + 25] - ee[t]; o.update({"TRUE cube moved cm": float(np.median(L(tc))), "TRUE cube moved >3 cm": float((L(tc) > 3).mean()), "TRUE hand moved cm": float(np.median(L(th))), "TRUE cube within 3 cm": float((L(cube[t + 25] - ee[t + 25]) < 3).mean()), "TRUE contact at end": float(con[t + 25].mean()), "imagined vs true cube cm": float(np.median(L(c[:, -1] - cube[t + 25]))), "imagined vs true hand cm": float(np.median(L(h[:, -1] - ee[t + 25])))})
        out[s] = {"n": n, **o}; print(f"[probe]   {s:34s}", {a: (np.round(b, 2).tolist() if isinstance(b, list) else round(b, 2)) for a, b in o.items()})
    return out
def encode(x):
    with torch.no_grad(): return model.encode({"pixels": ev.prepare_pixels(torch.from_numpy(x).to(dev).permute(0, 3, 1, 2), int(cfg.img_size))[:, None]})["emb"][:, 0].float()

NMAX = 400
def near():
    t = np.where(np.isin(ep, val) & (dist >= 5) & (dist < 10) & (op < .1) & ~con)[0]; t = t[(t - off[ep[t]] + 26 < ln[ep[t]])]
    g2 = np.random.default_rng(1); t = t[g2.permutation(len(t))]; _, first = np.unique(ep[t], return_index=True); t = np.sort(t[g2.permutation(first)[:NMAX]]); n = len(t)
    stay = np.zeros((n, 25, 5)); stay[:, :, 4] = close; S = {"expert": np.nan_to_num(np.stack([act[i:i + 25] for i in t])), "close in place": stay}
    A = np.stack([sc.transform(s.reshape(-1, 5)).reshape(n, HZ, BL * 5) for s in S.values()], 1)
    with h5py.File(H5, "r") as f: px = np.stack([f["pixels"][i] for i in t]); px1 = np.stack([f["pixels"][i + 25] for i in t])
    z0, z1 = encode(px), encode(px1); info = {"pixels": torch.zeros(n, len(S), 1, 1, device=dev)}
    object.__setattr__(model, "encode", lambda d: {**d, "emb": z0[:, None]})
    with torch.no_grad(): zh = model.rollout(info, torch.tensor(A, dtype=torch.float32, device=dev))["predicted_emb"].float().cpu().numpy()
    object.__delattr__(model, "encode"); q, k = read(zh); r1, _ = read(z1.cpu().numpy())
    held = L(cube[t + 25] - ee[t + 25]) < 3; inhand = L(q[:, :, -1, :3] - q[:, :, -1, 3:]) < 3; real = L(r1[:, :3] - r1[:, 3:]) < 3; e = inhand[:, 0]
    DI, CI, tc = L(q[:, 0, -1, :3] - q[:, 0, -1, 3:]), k[:, 0, -1] > .5, con[t + 25]
    o = {"n": n, "episodes": len(np.unique(ep[t])), "hand to cube cm, median": float(np.median(dist[t])), "truth: cube in hand": float(held.mean()), "reader on the real end frames: in hand": float(real.mean()),
         "imagined in hand": float(e.mean()), "imagined, of those truly in hand": float(e[held].mean()), "imagined, of those truly not": float(e[~held].mean()) if (~held).any() else None, "n truly in hand": int(held.sum()),
         "reader on the real end frames, of those truly in hand": float(real[held].mean()),
         "imagined contact at end": float((k[:, 0, -1] > .5).mean()), "truth: contact at end": float(con[t + 25].mean()), "imagined vs true cube cm, median": float(np.median(L(q[:, 0, -1, :3] - cube[t + 25]))),
         "imagined hand-cube distance cm, median, truly in hand": float(np.median(L(q[:, 0, -1, :3] - q[:, 0, -1, 3:])[held])), "true hand-cube distance cm, median, truly in hand": float(np.median(L(cube[t + 25] - ee[t + 25])[held])),
         "close in place: imagined in hand": float(inhand[:, 1].mean()), "close in place: imagined contact": float((k[:, 1, -1] > .5).mean()), **{f"imagined within {c} cm, truly in hand / truly not": [float((DI[held] < c).mean()), float((DI[~held] < c).mean())] for c in (2, 3, 4, 5, 7)},
         "imagined contact, truly in contact / truly not": [float(CI[tc].mean()), float(CI[~tc].mean())], "cube height imagined / true cm, truly in hand": [float(np.median(q[:, 0, -1, 2][held])), float(np.median(cube[t + 25][held, 2]))],
         "distance per frame": DI.round(3).tolist(), "contact prob per frame": k[:, 0, -1].round(3).tolist(), "true distance per frame": L(cube[t + 25] - ee[t + 25]).round(3).tolist(), "true contact per frame": tc.astype(int).tolist(), "frame": t.tolist(), "imagined in hand per frame": e.astype(int).tolist(), "truth per frame": held.astype(int).tolist()}
    print("[near]", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in o.items() if "per frame" not in a and a != "frame"}); return o
json.dump(near(), open(OUT, "w"), indent=1)
