"""Does a note block matter through the planner's COST? Same checkpoint, same 200 episodes, per-episode
seeding (cem seed 42), audit on; only the goal cost's per-dim weights change (the predictor still runs on the
whole note). Variants for a block [LO, HI): base, mask (block dropped from the cost), only (block alone),
x2, x4 (block up-weighted). Paired won/lost and an exact sign test against base.

  python scripts/diag/cost_weights_eval.py --policy .../weights_epoch_5.pt --lo 144 --hi 168 --out /scratch/costw/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--lo", type=int, required=True)
    ap.add_argument("--hi", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--only-variants", default="base,mask,only,x2,x4")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--h5", default="/scratch/cube_single_expert.h5", help="the recording (planner cache made from it)")
    a = ap.parse_args()
    from scipy.stats import binomtest

    from jepa_research.cube_planning import (cost_weights, planner_cache_dir, run_planning, subset_masks, summarize, summarize_audit,
                                             write_episodes_csv)

    r = f"{a.lo}:{a.hi}"
    specs = {"base": None, "mask": f"mask:{r}", "only": f"only:{r}", "x2": f"scale:{r}:2", "x4": f"scale:{r}:4"}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = json.loads((out / "costw.json").read_text()) if (out / "costw.json").exists() else {}
    succ = {k: np.array(v["_success"]) for k, v in done.items()}
    for name in a.only_variants.split(","):
        if name in done:
            continue
        w = None if specs[name] is None else cost_weights(a.dim, specs[name])
        res = run_planning(a.policy, 200, 42, a.batch, planner_cache_dir(a.h5), audit=True, cost_dim_weights=w,
                           log=lambda s: print(s, flush=True))
        write_episodes_csv(res, out / f"planning_episodes_{name}.csv")
        m = {**summarize(res["success"], res), **summarize_audit(res)}
        s = np.asarray(res["success"], int)
        succ[name] = s
        row = {"spec": specs[name], "_success": s.tolist(),
               **{k: m[k] for k in ("plan/all/success", "plan/must_move/success", "plan/turn_needed/success",
                                    "plan/turn_needed/success_pose15", "plan/audit/expert_rank") if k in m}}
        if name != "base" and "base" in succ:
            masks = subset_masks(res["move_cm"], res["goal_yaw_change_deg"])
            for sub, mk in masks.items():
                won = int(((s == 1) & (succ["base"] == 0) & mk).sum())
                lost = int(((s == 0) & (succ["base"] == 1) & mk).sum())
                row[f"vs_base/{sub}"] = {"won": won, "lost": lost,
                                         "p": binomtest(won, won + lost).pvalue if won + lost else 1.0}
        done[name] = row
        (out / "costw.json").write_text(json.dumps(done, indent=1))
        print("COSTW", name, json.dumps({k: v for k, v in row.items() if k != "_success"}), flush=True)


if __name__ == "__main__":
    main()
