"""Is CEM under-budget? Same checkpoint, same 200 episodes, per-episode seeding, audit on, at several
CEM budgets. The elite fraction is kept at 10% (topk scales with num_samples).

  python scripts/diag/cem_budget.py --policy .../weights_epoch_5.pt --out /scratch/budget/<run> [--only base,s2x,s4x,i2x]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

BUDGETS = {"base": {}, "s2x": {"num_samples": 600, "topk": 60}, "s4x": {"num_samples": 1200, "topk": 120},
           "i2x": {"n_steps": 60}, "oracle": {}}
# "oracle" is NOT A SCORE: CEM starts from the expert's recorded plan (ground truth), default budget.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=",".join(BUDGETS))
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--cache-dir", default="/scratch/_swm_cache")
    a = ap.parse_args()
    from jepa_research.cube_planning import run_planning, summarize, summarize_audit, write_episodes_csv

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = json.loads((out / "budget.json").read_text()) if (out / "budget.json").exists() else {}
    for name in a.only.split(","):
        if name in done:
            continue
        r = run_planning(a.policy, 200, 42, a.batch, a.cache_dir, audit=True, seeding="episode",
                         solver_overrides=BUDGETS[name], oracle_init=name == "oracle", log=lambda s: print(s, flush=True))
        write_episodes_csv(r, out / f"planning_episodes_{name}.csv")
        m = {**summarize(r["success"], r), **summarize_audit(r)}
        fail = ~np.asarray(r["success"], bool)
        c, e = np.asarray(r["cost_cem"]), np.asarray(r["cost_expert"])
        done[name] = {"solver": BUDGETS[name], "not_a_score": name == "oracle", "seconds": r["seconds"],
                      "success_all": m["plan/all/success"], "success_must_move": m["plan/must_move/success"],
                      "success_turn": m["plan/turn_needed/success"], "cost_cem_mean": float(np.nanmean(c)),
                      "cost_cem_median": float(np.nanmedian(c)), "expert_rank": m["plan/audit/expert_rank"],
                      "search_failures": int((fail & (e < c)).sum()), "model_failures": int((fail & (e >= c)).sum())}
        (out / "budget.json").write_text(json.dumps(done, indent=1))
        print("BUDGET", name, json.dumps(done[name]), flush=True)


if __name__ == "__main__":
    main()
