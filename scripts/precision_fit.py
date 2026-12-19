"""I16: fit the planner's per-dimension precision on a finished run (encoder + predictor frozen).

    python scripts/precision_fit.py --run /scratch/outputs/cube-sigreg-idm-s0                 # static
    python scripts/precision_fit.py --run /scratch/outputs/cube-sigreg-idm-s0 --mode head
    python scripts/precision_fit.py --run ... --mode static --basis pca

No leakage: fitted on training episodes only; the eval's held-out episodes and the episodes of
the 200 planning starts (seed 42; match --plan-episodes/--plan-seed to the eval's) are kept out,
and eval_run.py --precision refuses a file fitted on anything it scores. The file also records the
checkpoint and the recording it was fitted on; the eval refuses it for any other.

Writes <run>/precision/<mode>[-pca][-pred].pt and a .json with the settings, the per-dim
error variance at k = 1..H, calibration per horizon (train and held-out) and a summary of the
planning weights. Then plan with it:  scripts/eval_run.py --run <run> --precision <that .pt>.
See src/jepa_research/precision.py for what is fitted and why.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa_research.precision import PLANNER_CONTEXT, PLANNER_WINDOW, fit_precision  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a finished training run folder")
    ap.add_argument("--mode", choices=["static", "head"], default="static")
    ap.add_argument("--horizon", type=int, default=5, help="steps imagined (the planner's horizon: 5)")
    ap.add_argument("--basis", choices=["raw", "pca"], default="raw")
    ap.add_argument("--head-input", choices=["real", "pred"], default="real",
                    help="real: the current real note (weights cannot be gamed); pred: the imagined note "
                         "(candidate-dependent: planning must use --precision-mode nll)")
    ap.add_argument("--context", type=int, default=PLANNER_CONTEXT, help="real notes to start from (planner: 1)")
    ap.add_argument("--window", type=int, default=PLANNER_WINDOW, help="predictor window (planner: 3)")
    ap.add_argument("--max-clips", type=int, default=20000)
    ap.add_argument("--val-clips", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=2000, help="head training steps")
    ap.add_argument("--plan-episodes", type=int, default=200, help="the eval's --plan-episodes: their episodes are kept out")
    ap.add_argument("--plan-seed", type=int, default=42, help="the eval's --plan-seed")
    ap.add_argument("--plan-extra", type=int, default=0, help="the eval's --plan-extra: those rows' episodes are kept out "
                    "too (400 when settings are chosen on the dev rows 200-599)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", help="output .pt (default <run>/precision/<name>.pt)")
    a = ap.parse_args(argv)
    return fit_precision(a.run, a.mode, a.horizon, a.basis, a.head_input, a.context, a.window, a.max_clips,
                         a.val_clips, a.steps, a.device, out=a.out, log=lambda s: print(s, flush=True),
                         plan_episodes=a.plan_episodes, plan_seed=a.plan_seed, plan_extra=a.plan_extra)


if __name__ == "__main__":
    main()
