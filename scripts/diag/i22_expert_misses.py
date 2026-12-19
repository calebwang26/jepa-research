"""Does the expert training data ever show the hand moving near / touching the cube while the cube stays put?
Windows of 5 env steps (one block). CPU only; simulator columns, used to describe the dataset."""
import json, sys, numpy as np, h5py, hdf5plugin  # noqa
f = h5py.File("/scratch/cube_single_expert.h5", "r"); g = lambda k: np.asarray(f[k][:], dtype=np.float32)
cube, ee, con, op = 100 * g("privileged_block_0_pos")[:, :3], 100 * g("proprio_effector_pos")[:, :3], g("proprio_gripper_contact").reshape(-1) > .5, g("proprio_gripper_opening").reshape(-1)
ln, off = f["ep_len"][:].astype(int), f["ep_offset"][:].astype(int); n = len(cube); ep = np.repeat(np.arange(len(ln)), ln); assert len(ep) == n and (off == np.r_[0, np.cumsum(ln)[:-1]]).all()
K = 5; i = np.arange(n - K); i = i[ep[i] == ep[i + K]]; D = lambda a, j: np.linalg.norm(a[i + j] - a[i], axis=1); d = np.linalg.norm(ee - cube, axis=1)
hand, cm = D(ee, K), D(cube, K); near = np.minimum.reduce([d[i + j] for j in range(K + 1)]); touch = np.logical_or.reduce([con[i + j] for j in range(K + 1)]); held = np.logical_and.reduce([con[i + j] for j in range(K + 1)])
mv, st = hand > 3, cm < .5; carry = mv & (cm > 2); tot = len(i); R = {"windows": tot, "episodes": len(ln), "gripper_opening_quantiles": np.quantile(op, [0, .1, .5, .9, 1]).round(3).tolist()}
q = {"hand moves >3 cm": mv, "hand moves, cube carried (>2 cm)": carry, "hand moves, cube still": mv & st, "  ... and hand within 4 cm of cube at some step": mv & st & (near < 4), "  ... and touching at some step": mv & st & touch, "  ... and touching at every step": mv & st & held, "touching every step, hand moves >3 cm": held & mv}
for k, m in q.items(): R[k] = {"n": int(m.sum()), "share": float(m.mean()), "episodes": int(len(np.unique(ep[i[m]])))}; print(f"{k:50s} {m.sum():8d} {100 * m.mean():6.2f}%  in {R[k]['episodes']} episodes")
# approach that comes near and leaves without taking the cube: near at t, 15 steps later the hand is >8 cm away and the cube has not moved
K2 = 15; j = np.arange(n - K2); j = j[(ep[j] == ep[j + K2]) & (d[j] < 4) & (d[j + K2] > 8)]; s = np.linalg.norm(cube[j + K2] - cube[j], axis=1) < .5
was = np.array([np.linalg.norm(cube[off[ep[x]]] - cube[x]) > 2 for x in j[s]]); R["near then away with cube left (15 steps)"] = {"n": int(s.sum()), "of_which_cube_already_moved_this_episode": int(was.sum()), "of_which_cube_not_yet_moved": int((~was).sum()), "episodes_not_yet_moved": int(len(np.unique(ep[j[s]][~was])))}; print(R["near then away with cube left (15 steps)"])
json.dump(R, open(sys.argv[1], "w"), indent=1)
