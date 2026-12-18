import sys, json, numpy as np
sys.path.insert(0, "/scratch/repo-dev/src")
import jepa_research.cube_planning as cp
pos = [int(x) for x in open("/scratch/pos.txt").read().split(",")]
pol = "/scratch/outputs/cube-sigreg-idm-s0/checkpoints/weights_epoch_5.pt"
out = {}
for b in (50, 150):
    res = cp.run_planning(pol, 200, 42, 15, "/scratch/_swm_cache", only=pos, budget=b, track=True)
    out[b] = {k: np.asarray(res[k]).tolist() for k in ("position", "success", "min_reach_cm", "first_contact_step", "final_dist_cm", "move_cm")}
    print("BUDGET", b, "success", np.mean(res["success"]), "reached<=3cm", np.mean(res["min_reach_cm"] <= 3), "contact", np.mean(res["first_contact_step"] >= 0), flush=True)
    json.dump(out, open("/scratch/budget.json", "w"))
