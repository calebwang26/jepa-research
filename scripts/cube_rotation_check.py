"""Follow-up to the Cube headroom check: are rotations really missing from the note, or was
the linear probe just too weak? Probes fair targets (gripper yaw x2, cube yaw x4, since a
two-finger gripper repeats every 180 deg and a cube every 90 deg) with linear, kNN and
boosted-tree readouts. Run on the AWS box from the repo root; results are in
results/phase1/README.md."""
import sys, numpy as np
sys.path.insert(0, "src")
from jepa_research.load_pretrained import load_lewm, encode_episodes
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
m = load_lewm("quentinll/lewm-cube")
d = encode_episodes(m, "/home/ubuntu/.stable-wm/cube_single_expert.h5", n_episodes=250, stride=5, seed=1)
np.savez("/home/ubuntu/cube_enc.npz", z=d["z"], cls=d["cls"], ep=d["episode"], obs=d["observation"], by=d["privileged_block_0_yaw"], bp=d["privileged_block_0_pos"])
n=len(d["episode"]); obs=d["observation"].reshape(n,-1)
ey = np.arctan2(obs[:,16], obs[:,15]); by = d["privileged_block_0_yaw"].reshape(-1)
T = {"block_pos_x": d["privileged_block_0_pos"].reshape(n,-1)[:,0], "gripper_open": obs[:,17],
     "effector_yaw_cos2x": np.cos(2*ey), "effector_yaw_sin2x": np.sin(2*ey),
     "block_yaw_cos4x": np.cos(4*by), "block_yaw_sin4x": np.sin(4*by),
     "rel_yaw_cos4x": np.cos(4*(ey-by)), "rel_yaw_sin4x": np.sin(4*(ey-by))}
tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(d["z"], groups=d["episode"]))
for layer in ("z", "cls"):
    X = StandardScaler().fit(d[layer][tr]).transform(d[layer])
    P = PCA(32, random_state=0).fit(X[tr]).transform(X)
    for name, y in T.items():
        rl = r2_score(y[te], RidgeCV(alphas=np.logspace(-3,3,13)).fit(X[tr], y[tr]).predict(X[te]))
        rk = r2_score(y[te], KNeighborsRegressor(10, weights="distance").fit(P[tr], y[tr]).predict(P[te]))
        rg = r2_score(y[te], HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X[tr], y[tr]).predict(X[te]))
        print(f"{layer:3s} {name:20s} linear {rl:6.3f}  kNN {rk:6.3f}  boosted-trees {rg:6.3f}", flush=True)
