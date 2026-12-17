"""How many slots would evo call unfit in a trained run? Reads evo's per-slot fitness from a checkpoint.

  uv run python scripts/slot_census.py outputs/tworoom-sigreg-idm-evo-s0

Why: evo only helps where some slots stay useless. To find out whether an environment
has any, train with evo measuring but never resetting (evo.enabled=true evo.max_resets=0;
its loss is always 0, so training is identical to the same arm without evo), then run
this on the checkpoint. It counts:
  - slots below the bar now, at the run's noise_frac and at stricter ones;
  - slots evo WOULD have reset: below the bar for `patience` steps in a row.
Fitness is evo's running average per slot (see regularizers/evo.py), so it reflects the
last few thousand steps, not one batch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf


def evo_state(ckpt: dict) -> dict:
    """evo's buffers from a resume.pt, without the term's index prefix ('2.fitness' -> 'fitness')."""
    terms = ckpt["terms"]
    prefixes = {k.rsplit(".", 1)[0] for k in terms if k.endswith(".unfit_steps")}
    if len(prefixes) != 1:
        raise SystemExit("no evo state in this checkpoint (train with evo.enabled=true)")
    p = prefixes.pop() + "."
    return {k[len(p):]: v for k, v in terms.items() if k.startswith(p)}


def census(run: Path, fracs=(0.5, 0.75, 1.0)) -> str:
    path = run / "checkpoints" / "resume.pt"
    if not path.exists():
        raise SystemExit(f"{path}: no checkpoint")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    s = evo_state(ckpt)
    cfg = OmegaConf.load(run / "config.yaml")
    nf, patience = cfg.evo.noise_frac, cfg.evo.patience
    f, thr, err = s["fitness"], s["threshold"].item(), s["judge_err"].item()
    fresh = (s["cooldown_left"] == 0) & ~torch.isnan(f)   # reborn slots are still regrowing
    g = f[fresh]
    q = torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 1.0])
    out = [f"== {run.name}, step {ckpt['step']}",
           f"judge R2 {1 - err**2:.3f} (running, training batches); bar at noise_frac {nf}: {thr:.4f}",
           f"slots measured: {len(g)} of {len(f)} ({len(f) - len(g)} reborn or never measured, left out)",
           "fitness quantiles 0/5/25/50/75/100%: " + " ".join(f"{x:.4f}" for x in g.quantile(q).tolist())]
    for fr in sorted({nf, *fracs}):  # the run's own bar, plus stricter / looser ones
        out.append(f"  below the bar at noise_frac {fr}: {(g < thr * fr / nf).sum().item()}")
    out.append(f"would be reset now (below the bar >= patience {patience} steps): "
               f"{(s['unfit_steps'][fresh] >= patience).sum().item()}")
    out.append(f"resets actually done: {int(s['resets'].sum().item())}")
    return "\n".join(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    a = p.parse_args()
    print("\n\n".join(census(r) for r in a.run_dirs))
