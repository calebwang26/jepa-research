"""Backfill plan/audit/* (PlanAudit) for a run that was scored before the audit existed.

Re-plans the same 200 episodes (seed 42) with audit=True and writes, next to the run's outputs:
  <out>/audit.json                 plan/audit/* plus the rerun's own success rates (plan/audit/rerun/*)
  <out>/planning_episodes_audit.csv
merge_audit() then adds the plan/audit/* keys to the run's results metrics.json (never touches plan/*).

  python scripts/diag/backfill_audit.py --policy /scratch/outputs/<run>/checkpoints/weights_epoch_5.pt --out /scratch/backfill/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def merge_audit(metrics_path: Path, audit: dict) -> dict:
    m = json.loads(Path(metrics_path).read_text())
    target = m["metrics"] if "metrics" in m else m
    for k, v in audit.items():
        if k.startswith("plan/audit/"):
            target[k] = v
    Path(metrics_path).write_text(json.dumps(m, indent=2, default=float))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--cache-dir", default="/scratch/_swm_cache")
    a = ap.parse_args()
    from jepa_research.cube_planning import run_planning, summarize, summarize_audit, write_episodes_csv

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = run_planning(a.policy, a.episodes, a.seed, a.batch, a.cache_dir, audit=True,
                       log=lambda s: print(s, flush=True))
    write_episodes_csv(res, out / "planning_episodes_audit.csv")
    audit = summarize_audit(res)
    audit.update({"plan/audit/rerun/" + k[len("plan/"):]: v for k, v in summarize(res["success"], res).items()
                  if k.endswith("/success")})
    (out / "audit.json").write_text(json.dumps(audit, indent=2, default=float))
    print(json.dumps(audit, default=float))


if __name__ == "__main__":
    main()
