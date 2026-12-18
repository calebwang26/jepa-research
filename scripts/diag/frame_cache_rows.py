"""I21: which h5 rows does proposal_eval's head training read? Writes them as rows.npy for a frame cache.

The head is trained on every 5th frame of a seeded subset of the training episodes plus the held-out
(validation) episodes. Decoding those frames from the compressed h5 is the slow part (~75 min per arm). This
writes the exact rows (proposal.proposal_rows: the same episode choice and seeds as train_proposal, with the
validation episodes computed from the run exactly as proposal_eval does), so another process can decode them
once into a frame cache (frame_cache.FrameCache: rows.npy + frames.u8 + DONE) that every arm then reads.

Arms that share the recording, data_seed and train_split get the same rows (the encoder never decides which
frames are read), so one cache serves them all; pass --check-run for another arm to confirm.

  python scripts/diag/frame_cache_rows.py --run /scratch/outputs/cube-sigreg-none-s0 \\
      --h5 /scratch/cube_single_expert.h5 --out /scratch/frame_cache/rows.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training run folder (config.yaml)")
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out", required=True, help="where to write rows.npy")
    ap.add_argument("--check-run", action="append", default=[],
                    help="another run folder whose rows must be identical (repeatable)")
    # must match proposal_eval's head-training options (same defaults)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-pairs", type=int, default=200_000, help="0 = all")
    ap.add_argument("--val-pairs", type=int, default=20_000, help="0 = all")
    ap.add_argument("--head-seed", type=int, default=0)
    return ap.parse_args(argv)


def rows_for(run, a) -> np.ndarray:
    from jepa_research.proposal import proposal_rows, run_val_episodes

    _, val_eps = run_val_episodes(run, a.h5)
    return proposal_rows(Path(a.h5).expanduser(), val_eps, stride=a.stride, max_pairs=a.max_pairs or None,
                         val_pairs=a.val_pairs or None, seed=a.head_seed)


def main(argv=None):
    a = parse(argv)
    rows = rows_for(a.run, a)
    for other in a.check_run:
        if not np.array_equal(rows_for(other, a), rows):
            sys.exit(f"frame_cache_rows: {other} reads other rows than {a.run}; it needs its own cache")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, rows.astype(np.int64))
    print(f"[i21] {len(rows)} rows ({len(rows) * 224 * 224 * 3 / 2**30:.1f} GiB of 224x224x3 frames) -> {out}")


if __name__ == "__main__":
    main()
