"""Merge a planning-only rescore into a scored run, keeping the old planning numbers.

The rescore is an eval_run.py output folder made with --skip-probes --skip-drift (episode seeding, and
--plan-extra / --cem-* as chosen). In the run's results folder:
  - every old metric starting plan/ is copied to plan_legacy/... (once: an existing plan_legacy is kept)
    and then removed, so no stale plan/* key (e.g. an old distractor or action-prior row) survives;
  - the rescore's plan/* metrics go in;
  - planning_episodes*.csv: old files become *_legacy.csv (once), the rescore's are copied in;
  - result['plan_seeding'] and result['seconds']['planning*'] come from the rescore.

  python scripts/rescore_merge.py results/phase3/eval/<run> <downloaded rescore folder>
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def merge(run_dir: Path, rescore_dir: Path) -> dict:
    run_dir, rescore_dir = Path(run_dir), Path(rescore_dir)
    old = json.loads((run_dir / "metrics.json").read_text())
    new = json.loads((rescore_dir / "metrics.json").read_text())
    om, nm = old["metrics"], new["metrics"]
    new_plan = {k: v for k, v in nm.items() if k.startswith("plan/")}
    if not new_plan:
        raise ValueError(f"{rescore_dir}: no plan/* metrics (was planning skipped?)")
    if "plan_seeding" not in new:
        raise ValueError(f"{rescore_dir}: no plan_seeding record: not made by the current eval_run.py")
    has_legacy = any(k.startswith("plan_legacy/") for k in om)
    for k in [k for k in om if k.startswith("plan/")]:
        v = om.pop(k)
        if not has_legacy:
            om["plan_legacy/" + k[len("plan/"):]] = v
    om.update(new_plan)
    old["plan_seeding"] = new["plan_seeding"]
    for k, v in new.get("seconds", {}).items():
        if k.startswith("planning"):
            old.setdefault("seconds", {})[k] = v
    for f in sorted(rescore_dir.glob("planning_episodes*.csv")):
        dst = run_dir / f.name
        leg = run_dir / (f.stem + "_legacy.csv")
        if dst.exists() and not leg.exists():
            shutil.move(dst, leg)
        shutil.copy2(f, dst)
    (run_dir / "metrics.json").write_text(json.dumps(old, indent=2, default=float))
    return old


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    m = merge(Path(sys.argv[1]), Path(sys.argv[2]))["metrics"]
    print(f"{sys.argv[1]}: plan/all/success {m['plan/all/success']:.3f} (n={m['plan/all/n']}), "
          f"legacy {m.get('plan_legacy/all/success', float('nan')):.3f}")
