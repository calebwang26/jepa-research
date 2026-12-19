"""I15 compass ring: the math and the loss term. The model side is jepa_research/ring.py.

Design and why: docs/ideas/I15-compass-ring.md.

The ring is a fixed block [lo, hi) of the note (config `streams.ring`, an even
number of dims). Its dims are read as K = (hi - lo) / 2 pairs; each pair is put
on the unit circle right after the projector, so it holds an angle and nothing
else. The predictor may not guess the next ring freely: the next ring is the
current ring turned by one angle per pair, theta = theta_max * tanh(MLP(action,
view of the note)) (path integration, as head-direction cells do). Everything
here is plain tensor math with no learned thresholds.

RingTerm adds the ring's own anti-collapse. SIGReg asks every direction of the
note to look like a standard Gaussian; points on a circle can't, so the ring is
taken out of SIGReg (anti_collapse.py) and gets a circular version instead:
over the batch, each pair's phases should cover the circle evenly. For a pair
u = (cos phi, sin phi):

    m1 = mean_batch u                         = 0 when phases are spread out
    m2 = mean_batch (cos 2phi, sin 2phi)      = 0 also rules out two opposite clumps

    loss = weight * mean over frames and pairs of (|m1|^2 + |m2|^2)

|m1| is the "mean resultant length" of circular statistics: 1 when every clip
has the same phase (a collapsed ring), about 1/sqrt(B) for random phases.
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig, OmegaConf

from ..metrics.rank import effective_rank
from .base import Forward, LossTerm


def ring_normalize(z: torch.Tensor, lo: int, hi: int, eps: float) -> torch.Tensor:
    """z (..., D) with every pair of [lo, hi) scaled to unit length; other dims untouched."""
    r = z[..., lo:hi].float()
    pairs = r.unflatten(-1, (-1, 2))
    pairs = pairs / pairs.norm(dim=-1, keepdim=True).clamp_min(eps)  # exactly unit unless |pair| < eps
    return torch.cat([z[..., :lo], pairs.flatten(-2).to(z.dtype), z[..., hi:]], dim=-1)


def rotate(ring: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """ring (..., 2K) as K pairs (x, y); theta (..., K). Turns pair k by theta_k (float32)."""
    p = ring.float().unflatten(-1, (-1, 2))
    x, y = p[..., 0], p[..., 1]
    c, s = torch.cos(theta.float()), torch.sin(theta.float())
    return torch.stack([x * c - y * s, x * s + y * c], dim=-1).flatten(-2)


def circular_moments(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """u (B, ..., K, 2) unit pairs. Squared length of the batch mean of the first and second
    circular moments, shape (..., K) each. 0 = phases spread evenly; 1 = all the same."""
    x, y = u[..., 0], u[..., 1]
    m1 = u.mean(dim=0).pow(2).sum(-1)
    m2 = torch.stack([x * x - y * y, 2 * x * y], dim=-1).mean(dim=0).pow(2).sum(-1)
    return m1, m2


def pair_copying(u: torch.Tensor) -> torch.Tensor:
    """u (N, K, 2). Mean over pairs i != j of |E[u_i * conj(u_j)]|: 1 when two pairs always hold
    the same angle up to a fixed offset (copies), about 0 when they move independently."""
    K = u.size(1)
    if K < 2:
        return u.new_zeros(())
    z = torch.complex(u[..., 0].double(), u[..., 1].double())          # (N, K)
    c = (z.unsqueeze(2) * z.conj().unsqueeze(1)).mean(0).abs()          # (K, K)
    return ((c.sum() - c.diagonal().sum()) / (K * (K - 1))).float()


class RingTerm(LossTerm):
    """Circular uniformity on the ring block, plus the ring's logs.

    Logs (CSV prefix ring/):
      resultant, resultant2  mean |m1|, |m2| over frames and pairs (0 spread, 1 collapsed)
      theta_abs              mean |theta| in radians, the turn the model applies per step
      theta_zero_frac        share of (clip, step, pair) with |theta| < zero_tol: near 1 = the ring
                             only stores, it never integrates (the trivial "theta = 0" solution)
      pair_copy              how much the pairs copy each other (0 independent, 1 copies)
      ring_mse, rest_mse     prediction error on the ring dims and on the rest of the note
      norm_err               max | |pair| - 1 |, should stay ~0
    sparse_weight > 0 adds sparse_weight * mean |theta|: each step turns few pairs (Quessard et
    al., HAE). Off by default."""

    name = "ring"

    def __init__(self, lo: int, hi: int, weight: float, second_moment: bool = True,
                 sparse_weight: float = 0.0, zero_tol: float = 0.01):
        super().__init__()
        self.lo, self.hi, self.weight = lo, hi, weight
        self.second_moment, self.sparse_weight, self.zero_tol = second_moment, sparse_weight, zero_tol

    def forward(self, model, fwd: Forward):
        z = fwd.emb.float()
        u = z[..., self.lo : self.hi].unflatten(-1, (-1, 2))                # (B, T, K, 2)
        m1, m2 = circular_moments(u)
        unif = m1 + m2 if self.second_moment else m1
        loss = self.weight * unif.mean()
        out = {}
        theta = None
        if model is not None and hasattr(model, "ring_theta"):
            if self.sparse_weight > 0:
                theta = model.ring_theta(fwd.ctx_emb, fwd.ctx_act)
                sparse = theta.float().abs().mean()
                loss = loss + self.sparse_weight * sparse
                out["sparse"] = sparse.detach()
            else:
                with torch.no_grad():
                    theta = model.ring_theta(fwd.ctx_emb, fwd.ctx_act)
        with torch.no_grad():
            if theta is not None:
                a = theta.detach().float().abs()
                out.update(theta_abs=a.mean(), theta_zero_frac=(a < self.zero_tol).float().mean())
            pe = (fwd.pred_emb - fwd.tgt_emb).float().pow(2)
            D = pe.size(-1)
            out.update(
                resultant=m1.sqrt().mean(), resultant2=m2.sqrt().mean(),
                pair_copy=pair_copying(u.detach().flatten(0, 1)),
                ring_mse=pe[..., self.lo : self.hi].mean(),
                rest_mse=(pe.sum(-1) - pe[..., self.lo : self.hi].sum(-1)).mean() / (D - (self.hi - self.lo)),
                norm_err=(u.norm(dim=-1) - 1).abs().max(),
            )
        return {"loss": loss, "uniformity": unif.mean().detach(), **out}

    def rank_logs(self, z: torch.Tensor) -> dict[str, float]:
        rest = torch.cat([z[:, : self.lo], z[:, self.hi :]], dim=-1)
        return {"eff_rank": effective_rank(z[:, self.lo : self.hi]), "rest_eff_rank": effective_rank(rest)}


def ring_range(cfg: DictConfig) -> tuple[int, int] | None:
    """(lo, hi) of the ring if streams.ring is enabled, else None. Expects resolved ranges."""
    st = cfg.get("streams")
    r = st.get("ring") if st else None
    if not (r and r.enabled):
        return None
    from .streams import resolve_range

    lo, hi = resolve_range(r.range, cfg.embed_dim)
    return lo, hi


def check_ring(cfg: DictConfig) -> None:
    """Refuse settings the ring was not built or tested for, rather than guess."""
    rr = ring_range(cfg)
    if rr is None:
        return
    lo, hi = rr
    if (hi - lo) % 2:
        raise ValueError(f"streams.ring.range {[lo, hi]} must hold an even number of dims (pairs)")
    for key, what in (("sur.enabled", "SUR"), ("evo.enabled", "evo")):
        if OmegaConf.select(cfg, key):
            raise ValueError(f"streams.ring with {what} is not supported (refused rather than guessed)")


def build_ring(cfg: DictConfig) -> list[LossTerm]:
    rr = ring_range(cfg)
    if rr is None:
        return []
    r = cfg.streams.ring
    return [RingTerm(*rr, weight=float(r.uniform_weight), second_moment=bool(r.second_moment),
                     sparse_weight=float(r.sparse_weight), zero_tol=float(r.zero_tol))]


def model_overrides(cfg: DictConfig, act_dim: int) -> dict:
    """Keys that turn LeWM's model config into a RingJEPA (lewm.model_config). {} when off."""
    rr = ring_range(cfg)
    if rr is None:
        return {}
    r = cfg.streams.ring
    return {
        "_target_": "jepa_research.ring.RingJEPA",
        "ring_lo": rr[0], "ring_hi": rr[1],
        "ring_note_dim": int(cfg.embed_dim), "ring_act_dim": int(act_dim),
        "ring_note_view": int(r.note_view), "ring_hidden": int(r.hidden),
        "ring_theta_max": float(r.theta_max), "ring_eps": float(r.eps),
    }
