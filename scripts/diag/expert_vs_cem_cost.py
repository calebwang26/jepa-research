"""On idm-s0's no-contact must-move episodes: the planner's own cost of (a) the plan CEM settled
on at the first solve and (b) the expert's recorded 25 actions (5 blocks of 5) from the same start.
Lower expert cost than CEM's = search failure; higher = the model/cost does not see the expert plan
reaching the goal."""
import sys, json, csv, numpy as np, torch
sys.path.insert(0, "/scratch/repo-dev/src")
import hdf5plugin, h5py
import stable_worldmodel as swm
from sklearn.preprocessing import StandardScaler
import jepa_research.cube_planning as cp

rows = list(csv.DictReader(open("/scratch/idm_s0_episodes.csv")))
pos = [int(x) for x in open("/scratch/pos.txt").read().split(",")]
with h5py.File("/scratch/cube_single_expert.h5", "r", swmr=True) as f:
    A = f["action"][:]
A_ok = A[~np.isnan(A).any(1)]
scaler = StandardScaler().fit(A_ok)
expert = {}
for p in pos:
    r = int(rows[p]["row"])
    a = scaler.transform(A[r:r + 25]).astype(np.float32)      # (25, 5), normalised like the planner
    expert[p] = a.reshape(5, 25)                              # 5 blocks of 5 env actions
order = list(pos)
rec = []
orig = swm.solver.CEMSolver.solve

def solve(self, info_dict, init_action=None):
    out = orig(self, info_dict, init_action)
    if getattr(self, "_seen", False):
        return out
    self._seen = True
    n = len(next(iter(info_dict.values())))
    batch_pos = [order.pop(0) for _ in range(n)]
    cand = torch.stack([out["actions"].to(self.device, self.dtype),
                        torch.from_numpy(np.stack([expert[p] for p in batch_pos])).to(self.device, self.dtype),
                        torch.zeros_like(out["actions"]).to(self.device, self.dtype)], dim=1)  # (n, 3, H, 25)
    c = np.zeros((n, 3))
    for i in range(n):  # the solver scores one env at a time (solver.batch_size=1); do the same
        infos = {}
        for k, v in info_dict.items():
            v = v[i:i + 1]
            if torch.is_tensor(v):
                v = v.to(self.device, self.dtype if v.is_floating_point() else None)
                infos[k] = v.unsqueeze(1).expand(1, 3, *v.shape[1:])
            elif isinstance(v, np.ndarray):
                infos[k] = np.repeat(v[:, None], 3, axis=1)
        with torch.no_grad():
            c[i] = self.model.get_cost(infos, cand[i:i + 1]).float().cpu().numpy()[0]
    for i, p in enumerate(batch_pos):
        rec.append({"position": p, "cem": float(c[i, 0]), "expert": float(c[i, 1]), "zero": float(c[i, 2])})
    print("COST", [(r["position"], round(r["cem"], 2), round(r["expert"], 2), round(r["zero"], 2)) for r in rec[-n:]], flush=True)
    return out

swm.solver.CEMSolver.solve = solve
res = cp.run_planning("/scratch/outputs/cube-sigreg-idm-s0/checkpoints/weights_epoch_5.pt", 200, 42, 15,
                      "/scratch/_swm_cache", only=pos, track=True)
succ = dict(zip(res["position"].tolist(), res["success"].tolist()))
for r in rec:
    r["success"] = bool(succ[r["position"]])
json.dump(rec, open("/scratch/expert_cost.json", "w"))
print("DONE", len(rec))
