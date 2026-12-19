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

prog  (S3) progress block, the "how far along" stream (critic / dopamine counterpart).
      Teacher: hindsight. A later frame of the same episode is a goal that was
      in fact reached; frames farther apart in time should be farther apart in
      the block. Prior work: Time-to-Goal (2611.05847, on a frozen encoder),
      SD-JEPA (2605.31111, a subspace), VF-JEPA (2601.00844); here it trains the
      encoder, on its own block only.

      Each clip brings its 4 frames (times 0..3) plus one later frame of the
      same episode at time 3 + u, u drawn from 1..max_ahead clip frames and
      clipped at the episode end (data.py, FrameClips.later_step). For every
      triple of these frames at times a < b < c (strictly), two hinge terms:

          relu(margin + D(a, b) - D(a, c))   the anchor's distance grows with the gap
          relu(margin + D(b, c) - D(a, c))   so does the distance to the later frame (the goal)

      D(x, y) = ||p_x - p_y||^2 / (2 sum_d Var_batch(p_d) + eps) on the block p
      only, the variance taken over the clip frames of the batch; about 1 for
      two unrelated frames. As in `slow`, the variance stays
      in the graph so D is scale invariant: the margin cannot be met by
      inflating the block. 10 triples per clip; 7 when u is clipped to 0 and
      the later frame ties with frame 3 (triples holding both are dropped).

      Known failure to watch (not fixed here): the ranking can be met from arm
      pose alone. The eval's per-block rotation reader will tell.

body  (I17 A) body block: the robot's own proprioception, read from this block only
      (a forward model [block_t, action_t] -> proprio_{t+1}, plus a same-time readout).
      Range, overlap check and run suffix (-body) are handled here like slow and prog;
      the loss is regularizers/body.py, design docs/ideas/I17-body-and-contact.md.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig

from ..metrics.rank import effective_rank
from .base import Forward, LossTerm

BLOCKS = ("slow", "prog", "body", "ring")  # body: I17, its loss lives in body.py; ring: I15, regularizers/ring.py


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
    from .ring import check_ring

    check_ring(cfg)


def run_suffix(cfg: DictConfig) -> str:
    """-slow, -prog, -body, -ring, -slow-prog, ...: one part per enabled block, so arms can't collide."""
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


def _triples(T: int) -> torch.Tensor:
    """Every (a, b, c), a < b < c, over the T clip frames plus the later frame (index T)."""
    return torch.combinations(torch.arange(T + 1), r=3)


class ProgTerm(LossTerm):
    """S3: hindsight temporal ranking on the block [lo, hi), including one later frame per clip."""

    name = "prog"

    def __init__(self, lo: int, hi: int, weight: float, margin: float, eps: float):
        super().__init__()
        self.lo, self.hi, self.weight, self.margin, self.eps = lo, hi, weight, margin, eps

    def forward(self, model, fwd: Forward):
        if "later_emb" not in fwd.extra:
            raise ValueError("streams.prog needs the later frame (pixels_later, later_dt) in every batch")
        z = torch.cat([fwd.emb, fwd.extra["later_emb"]], dim=1).float()        # (B, T+1, D)
        B, T1 = z.shape[:2]
        p = z[..., self.lo : self.hi]
        t = torch.arange(T1 - 1, device=z.device, dtype=torch.float32).expand(B, -1)
        t = torch.cat([t, fwd.extra["later_dt"].float().view(B, 1)], dim=1)     # (B, T+1) times
        scale = 2 * p[:, :-1].flatten(0, 1).var(dim=0, unbiased=False).sum() + self.eps  # clip frames' spread
        a, b, c = _triples(T1 - 1).to(z.device).unbind(1)
        dist = lambda i, j: (p[:, i] - p[:, j]).pow(2).sum(-1) / scale          # (B, n_triples)
        d_ab, d_bc, d_ac = dist(a, b), dist(b, c), dist(a, c)
        valid = ((t[:, a] < t[:, b]) & (t[:, b] < t[:, c])).float()             # drop ties at the episode end
        n = valid.sum().clamp_min(1)
        hinge = (torch.relu(self.margin + d_ab - d_ac) + torch.relu(self.margin + d_bc - d_ac)) * valid
        loss = hinge.sum() / (2 * n)
        with torch.no_grad():
            wrong = (((d_ab >= d_ac).float() + (d_bc >= d_ac).float()) * valid).sum() / (2 * n)
            rest = _rest(z, self.lo, self.hi)
            rs = 2 * rest[:, :-1].flatten(0, 1).var(dim=0, unbiased=False).sum() + self.eps
            rd = lambda i, j: (rest[:, i] - rest[:, j]).pow(2).sum(-1) / rs
            r_ab, r_bc, r_ac = rd(a, b), rd(b, c), rd(a, c)
            rest_wrong = (((r_ab >= r_ac).float() + (r_bc >= r_ac).float()) * valid).sum() / (2 * n)
        return {"loss": self.weight * loss, "rank_loss": loss.detach(),
                "wrong_order": wrong,            # share of pairs ranked the wrong way (no margin)
                "rest_wrong_order": rest_wrong,  # the same read on the rest of the note, for comparison
                "far_dist": (d_ac * valid).sum().detach() / n,  # mean D over the triples' long spans
                "later_dt": t[:, -1].mean(),
                "triples": valid.sum(1).mean(),  # per clip: 10, or 7 at an episode end
                "var": p.flatten(0, 1).var(dim=0).mean().detach()}

    def rank_logs(self, z: torch.Tensor) -> dict[str, float]:
        return {"eff_rank": effective_rank(z[:, self.lo : self.hi]),
                "rest_eff_rank": effective_rank(_rest(z, self.lo, self.hi))}


def build_streams(cfg: DictConfig, action_dim_packed: int | None = None) -> list[LossTerm]:
    st = cfg.get("streams")
    if not st:
        return []
    terms: list[LossTerm] = []
    if st.slow.enabled:
        s = st.slow
        lo, hi = resolve_range(s.range, cfg.embed_dim)
        terms.append(SlowTerm(lo, hi, float(s.weight), float(s.eps)))
    if st.get("prog") and st.prog.enabled:
        g = st.prog
        lo, hi = resolve_range(g.range, cfg.embed_dim)
        terms.append(ProgTerm(lo, hi, float(g.weight), float(g.margin), float(g.eps)))
    if st.get("body") and st.body.enabled:  # I17 (A): the body block, regularizers/body.py
        if action_dim_packed is None:
            raise ValueError("streams.body needs the packed action size (its forward model reads the action)")
        from .body import build_body

        terms += build_body(cfg, action_dim_packed)
    if st.get("ring") and st.ring.enabled:
        from .ring import build_ring

        terms += build_ring(cfg)
    return terms
