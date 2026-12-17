"""Phase 1 planning check on OGBench Cube: does the published LeWM model's planner fail
more often when rotation matters?

The protocol lives in src/jepa_research/cube_planning.py (shared with eval_run.py).
One row per episode with facts about the start and goal, so we can ask *which*
episodes fail:

  - rel_yaw_deg: angle between the gripper's fingers and the cube's faces at the start
    (0 = aligned, 45 = worst; uses the 180-deg gripper and 90-deg cube symmetries)
  - goal_yaw_change_deg: how much the cube must turn between start and goal
  - move_cm: how far the cube must move
  - lifted / in_contact at start (is the cube already held?)

Run on a GPU box from the repo root:
    python scripts/cube_plan_check.py --num-eval 200 --policy quentinll/lewm-cube
    python scripts/cube_plan_check.py --num-eval 200 --policy random
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_research.cube_planning import run_planning, write_episodes_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="quentinll/lewm-cube")
    ap.add_argument("--num-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=25, help="episodes run at once (each is a simulator process)")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".stable-wm"))
    ap.add_argument("--out", default="results/phase1/cube_planning")
    args = ap.parse_args()

    out = Path(args.out)
    res = run_planning(args.policy, args.num_eval, args.seed, args.batch, args.cache_dir,
                       video_dir=(out / "videos") if args.policy != "random" else None,
                       log=lambda s: print(s, flush=True))
    name = "random" if args.policy == "random" else "lewm"
    write_episodes_csv(res, out / f"episodes_{name}.csv")
    print(f"[{name}] success {res['success'].mean():.3f} over {len(res['success'])} episodes in {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
