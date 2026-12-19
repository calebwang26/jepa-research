"""Square-visible planning with the goal carrying the observation's OWN square (its state at the goal frame's step) instead of
an independent one. Everything else is eval_run.py's square-visible pass. Asks whether the mismatch in colour causes the drop.
usage: ddrift_matched_square.py --run /scratch/outputs/<run> --h5 ... --out DIR [--limit N] [--square-from CONFIG]
--square-from: another run's config.yaml whose square to paint, for a run never trained with one (the baseline)."""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import jepa_research.cube_planning as cp  # noqa: E402
import jepa_research.evaluation as ev  # noqa: E402
from jepa_research.distractor import Distractor  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402


class MatchedPainter(cp.PlanningPainter):
    def __init__(self, distractor, episodes, starts, goal_offset):
        super().__init__(distractor, episodes, starts, goal_offset)
        g = [self.d.state(int(e), [int(s) + self.goal_offset]) for e, s in zip(self.ep, self.start)]
        self.goal_xy, self.goal_rgb = np.concatenate([x for x, _ in g]), np.concatenate([c for _, c in g])


def main():
    ap = argparse.ArgumentParser()
    for a in ("--run", "--h5", "--out", "--cache-dir"):
        ap.add_argument(a, required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    ap.add_argument("--square-from", type=Path, help="config.yaml of the run whose square to paint")
    a = ap.parse_args()
    own = Distractor.from_cfg(OmegaConf.load(a.run / "config.yaml"))
    if own is not None and a.square_from:
        sys.exit(f"{a.run.name} was trained with its own distractor; --square-from is for runs without one")
    d = own if a.square_from is None else Distractor.from_cfg(OmegaConf.load(a.square_from))
    if d is None:
        sys.exit(f"{a.square_from or a.run.name} has no distractor (pass --square-from for a run trained without one)")
    cp.PlanningPainter = MatchedPainter
    a.out.mkdir(parents=True, exist_ok=True)
    # 200 rows, seed 42, batch 25, per-episode seeding: eval_run.py's defaults
    res = cp.run_planning(str(ev.pick_checkpoint(a.run)), 200, 42, 25, a.cache_dir, dataset_name=a.h5.stem, distractor=d,
                          seeding="episode", log=lambda s: print(s, flush=True), only=list(range(a.limit)) if a.limit else None)
    cp.write_episodes_csv(res, a.out / "planning_episodes_matched.csv")
    s = cp.summarize(res["success"], res)
    (a.out / "matched.json").write_text(json.dumps({k: v for k, v in s.items()}, indent=1, default=float))
    print("[matched]", {k: round(float(v), 3) for k, v in s.items() if k.endswith("success")})


if __name__ == "__main__":
    main()
