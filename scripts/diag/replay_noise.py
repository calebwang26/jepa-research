"""How much does planning success move when the SAME checkpoint re-plans the SAME 200 episodes?

  python scripts/diag/replay_noise.py --policy /scratch/outputs/<run>/checkpoints/weights_epoch_5.pt --out /scratch/replay/<run>

Plans (audit off), saving per-episode success and final distance for each:
  batch25           LeWM's seeding, batch 25 (= how runs were scored): compare with the scored CSV
  ep42_b25, ep42_b10  per-episode seeding, cem_seed 42, at two batch sizes: identical if seeding works
                      (ep42_b10 on the first --exact-n episodes only)
  ep43_b25, ep44_b25  more per-episode replays: replay standard deviation over ep42/43/44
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
    ap.add_argument("--out", required=True)
    ap.add_argument("--exact-n", type=int, default=50)
    ap.add_argument("--cache-dir", default="/scratch/_swm_cache")
    a = ap.parse_args()
    from jepa_research.cube_planning import run_planning, summarize

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plans = [("batch25", dict(batch=25, seeding="batch")), ("ep42_b25", dict(batch=25, seeding="episode", cem_seed=42)),
             ("ep42_b10", dict(batch=10, seeding="episode", cem_seed=42, only=list(range(a.exact_n)))),
             ("ep43_b25", dict(batch=25, seeding="episode", cem_seed=43)),
             ("ep44_b25", dict(batch=25, seeding="episode", cem_seed=44))]
    res_all = json.loads((out / "replay.json").read_text()) if (out / "replay.json").exists() else {}
    for name, kw in plans:
        if name in res_all:
            continue
        batch = kw.pop("batch")
        r = run_planning(a.policy, 200, 42, batch, a.cache_dir, log=lambda s: print(s, flush=True), **kw)
        sm = summarize(r["success"], r)
        res_all[name] = {"position": r["position"].tolist(), "success": r["success"].astype(int).tolist(),
                         "final_dist_cm": np.round(r["final_dist_cm"], 4).tolist(),
                         **{k: v for k, v in sm.items() if k.endswith("/success")}}
        (out / "replay.json").write_text(json.dumps(res_all))
        print(name, {k: round(v, 3) for k, v in sm.items() if k.endswith("/success")}, flush=True)


if __name__ == "__main__":
    main()
