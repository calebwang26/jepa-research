"""Streams (I13): fixed blocks of the note, each with its own job and grounded teacher.

Design and why: docs/ideas/I13-streams.md. Build brief: docs/worker-briefs/streams.md.

The note z has D = embed_dim numbers. A block is a fixed half-open index range
[lo, hi) chosen in the config before training. Nothing about the split is
learned: the ranges are plain ints and never receive gradients. Each block gets
one extra loss that touches only its own dims; SIGReg and the prediction loss
still act on the whole note, so the model, the checkpoint format and the
planner are unchanged.

Ranges in the config may count from the end, Python-style: [-24, 0] means the
last 24 dims (an end of 0 or below counts from D). `resolve_streams` rewrites
them as explicit [lo, hi] at load time, so the saved config.yaml names exact
indices and the eval can fit readers on each block alone.

slow  (S2) persistence block, the "what stays the same" stream.
      Teacher: time itself. A variable that barely changes between consecutive
      frames of a clip but differs between clips (cube pose at rest, object
      identity) is what object permanence keeps. Prior work: Slow SVReg (Ren ...
      LeCun, arXiv 2611.35007) reserves 1/8 of the latent as slow channels;
      slow feature analysis (Wiskott & Sejnowski 2002) is the classical form.

      Loss, per block dim d, averaged over the block:

          slowness_d = E[(z_{t+1,d} - z_{t,d})^2] / (Var_batch(z_d) + eps)

      numerator over every consecutive pair of real frames in the clip, variance
      over every frame of the batch. 0 = constant within a clip, 2 = no memory
      at all (independent frames), so it reads like 2 x (1 - lag-1 autocorrelation).

      The variance is NOT detached. With it in the graph the ratio is scale
      invariant: multiplying z_d by any c leaves it unchanged, so the block
      cannot win by shrinking (which a detached variance would reward: smaller
      steps, same denominator) or by inflating. The only way down is to make
      the dim change little within a clip relative to how much it differs
      across clips, which is the slow-feature objective (minimise E[dz^2] at
      fixed variance). eps only matters if a dim's variance nearly vanishes.

      What it cannot rule out (logged, not fixed): the block filling with the
      easiest slow thing (cube position rather than rotation), or with copies
      of one slow factor; SIGReg on the whole note works against copies, and
      the block's effective rank is logged to watch it.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig

from ..metrics.rank import effective_rank
from .base import Forward, LossTerm

BLOCKS = ("slow",)


def resolve_range(rng, D: int) -> list[int]:
    """[lo, hi) with Python-style negatives (an end <= 0 counts from D) -> explicit 0 <= lo < hi <= D."""
    lo, hi = (int(v) for v in rng)
    lo = lo + D if lo < 0 else lo
    hi = hi + D if hi <= 0 else hi
    if not 0 <= lo < hi <= D:
        raise ValueError(f"stream block range {list(rng)} is outside a {D}-dim note (resolved [{lo}, {hi}])")
    return [lo, hi]


def resolve_streams(cfg: DictConfig) -> None:
    """Rewrite every block's range as explicit indices, in place, and refuse overlapping enabled blocks."""
    st = cfg.get("streams")
    if not st:
        return
    taken = []
    for name in BLOCKS:
        b = st.get(name)
        if b is None:
            continue
        b.range = resolve_range(b.range, cfg.embed_dim)
        if b.enabled:
            for other, (lo, hi) in taken:
                if b.range[0] < hi and lo < b.range[1]:
                    raise ValueError(f"streams.{name} {b.range} overlaps streams.{other} {[lo, hi]}")
            taken.append((name, b.range))


def run_suffix(cfg: DictConfig) -> str:
    """-slow, -prog, -slow-prog: one part per enabled block, so arms can't collide."""
    st = cfg.get("streams") or {}
    return "".join(f"-{n}" for n in BLOCKS if st.get(n) and st[n].enabled)


def slowness(b: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """b: (B, T, k) block notes. Returns (mean over dims of E[dz^2] / (Var + eps), per-dim variance)."""
    step = (b[:, 1:] - b[:, :-1]).pow(2).mean(dim=(0, 1))        # (k,) consecutive real frames
    var = b.flatten(0, 1).var(dim=0, unbiased=False)             # (k,) every frame of the batch
    return (step / (var + eps)).mean(), var


def _rest(z: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    return torch.cat([z[..., :lo], z[..., hi:]], dim=-1)


class SlowTerm(LossTerm):
    """S2: variance-normalised slowness on the block [lo, hi) of every real note."""

    name = "slow"

    def __init__(self, lo: int, hi: int, weight: float, eps: float):
        super().__init__()
        self.lo, self.hi, self.weight, self.eps = lo, hi, weight, eps

    def forward(self, model, fwd: Forward):
        z = fwd.emb.float()
        slow, var = slowness(z[..., self.lo : self.hi], self.eps)
        with torch.no_grad():  # the rest of the note, for comparison only
            rest_slow, rest_var = slowness(_rest(z, self.lo, self.hi), self.eps)
        return {"loss": self.weight * slow, "slowness": slow.detach(), "var": var.detach().mean(),
                "rest_slowness": rest_slow, "rest_var": rest_var.mean()}

    def rank_logs(self, z: torch.Tensor) -> dict[str, float]:
        """On logged rows only (an SVD): effective rank of the block and of the rest. z: (N, D)."""
        return {"eff_rank": effective_rank(z[:, self.lo : self.hi]),
                "rest_eff_rank": effective_rank(_rest(z, self.lo, self.hi))}


def build_streams(cfg: DictConfig) -> list[LossTerm]:
    st = cfg.get("streams")
    if not st:
        return []
    terms: list[LossTerm] = []
    if st.slow.enabled:
        s = st.slow
        lo, hi = resolve_range(s.range, cfg.embed_dim)
        terms.append(SlowTerm(lo, hi, float(s.weight), float(s.eps)))
    return terms
