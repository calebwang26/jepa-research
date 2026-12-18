"""The `anti_collapse` switch: what stops every frame getting the same note.

The cheat being prevented: the same network writes the predictions AND the
targets, so "every frame -> the same note" makes prediction trivially perfect.

  none        nothing. Expected to collapse (or at least degrade); that's the point.
  sigreg      LeWM's default: notes must look like a standard Gaussian from
              1,024 random viewing angles. Weight 0.09. The bar to beat.
  vicreg      two rules on the batch of notes: every slot must vary (std >= 1),
              and no two slots may move together (covariance -> 0).
  ema_target  targets come from a slow-moving copy of the encoder that gets no
              gradients, so the model can't drag the target toward its guess.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

from ..lewm import sigreg_class
from .base import Forward, LossTerm
from .ring import ring_normalize, ring_range

CHOICES = ("none", "ema_target", "vicreg", "sigreg")


def _drop(z: torch.Tensor, skip: tuple[int, int] | None) -> torch.Tensor:
    """z without the dims [lo, hi) (the I15 ring block, which lives on circles, not a Gaussian)."""
    if skip is None:
        return z
    lo, hi = skip
    return torch.cat([z[..., :lo], z[..., hi:]], dim=-1)


class SIGRegTerm(LossTerm):
    """LeWM's SIGReg on all notes of the clip, exactly as in third_party/le-wm/train.py.
    skip=(lo, hi): leave those dims out (streams.ring); None = the whole note."""

    name = "sigreg"

    def __init__(self, weight: float, knots: int, num_proj: int, skip: tuple[int, int] | None = None):
        super().__init__()
        self.weight, self.skip = weight, skip
        self.sigreg = sigreg_class()(knots=knots, num_proj=num_proj)

    def forward(self, model, fwd: Forward):
        raw = self.sigreg(_drop(fwd.emb, self.skip).transpose(0, 1))  # LeWM's SIGReg wants (T, B, D)
        return {"loss": self.weight * raw, "raw": raw.detach()}


def vicreg_terms(z: torch.Tensor, std_target: float = 1.0, eps: float = 1e-4):
    """Variance and covariance penalties of VICReg (Bardes et al. 2022) on (N, D) notes.

    variance:   mean over slots of max(0, std_target - std). Zero once every slot varies.
    covariance: sum of squared off-diagonal covariances / D. Zero when slots are decorrelated.
    """
    z = z.float()
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + eps)
    var_loss = F.relu(std_target - std).mean()
    n, d = z.shape
    cov = (z.T @ z) / (n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / d
    return var_loss, cov_loss


class VICRegTerm(LossTerm):
    """VICReg's variance + covariance terms, applied per clip position and averaged
    over positions (frames of one clip are correlated, so we don't pool them; this
    mirrors SIGReg, which is also computed per position).

    Weights: VICReg uses (invariance, variance, covariance) = (25, 25, 1). Our
    prediction loss plays the invariance role at weight 1, so we keep their ratios:
    variance 1, covariance 1/25 = 0.04. That rescaling is our choice.
    """

    name = "vicreg"

    def __init__(self, var_weight: float, cov_weight: float, std_target: float, skip=None):
        super().__init__()
        self.var_weight, self.cov_weight, self.std_target, self.skip = var_weight, cov_weight, std_target, skip

    def forward(self, model, fwd: Forward):
        emb = _drop(fwd.emb, self.skip)
        var_l, cov_l = zip(*(vicreg_terms(emb[:, t], self.std_target) for t in range(emb.size(1))))
        var_l, cov_l = torch.stack(var_l).mean(), torch.stack(cov_l).mean()
        loss = self.var_weight * var_l + self.cov_weight * cov_l
        return {"loss": loss, "var": var_l.detach(), "cov": cov_l.detach()}


class EMATarget(nn.Module):
    """A slow-moving copy of the encoder + projector that writes the target notes.

    After each optimizer step: target <- m * target + (1 - m) * online, with m
    rising from momentum_start (0.996) to momentum_end (1.0) on a cosine curve
    over training (as in BYOL and I-JEPA). The copy never receives gradients.

    Our choice: the copy runs in train mode, so its BatchNorm uses batch
    statistics like the online encoder does (as BYOL's target network does).
    Its BatchNorm running stats are copied from the online network.
    """

    def __init__(self, model: nn.Module, momentum_start: float, momentum_end: float, total_steps: int):
        super().__init__()
        # I15 ring (RingJEPA): the target notes get the same unit-circle pairs as the online ones
        self.ring = (model.ring_lo, model.ring_hi, model.ring_eps) if hasattr(model, "ring_lo") else None
        self.encoder = copy.deepcopy(model.encoder)
        self.projector = copy.deepcopy(model.projector)
        for p in self.parameters():
            p.requires_grad_(False)
        self.m0, self.m1, self.total = momentum_start, momentum_end, max(1, total_steps)

    def momentum(self, step: int) -> float:
        frac = min(step, self.total) / self.total
        return self.m1 - (self.m1 - self.m0) * (math.cos(math.pi * frac) + 1) / 2

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Same as JEPA.encode's note computation, with the target weights. (B, T, ...) -> (B, T, D)."""
        b, t = pixels.shape[:2]
        x = pixels.float().flatten(0, 1)
        cls = self.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        z = self.projector(cls).view(b, t, -1)
        return z if self.ring is None else ring_normalize(z, *self.ring)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> float:
        m = self.momentum(step)
        for tgt, src in ((self.encoder, model.encoder), (self.projector, model.projector)):
            for p_t, p_o in zip(tgt.parameters(), src.parameters()):
                p_t.mul_(m).add_(p_o.detach(), alpha=1 - m)
            for b_t, b_o in zip(tgt.buffers(), src.buffers()):
                b_t.copy_(b_o)
        return m


def build_anti_collapse(cfg: DictConfig, model: nn.Module, total_steps: int):
    """Returns (loss terms to add, EMA target or None)."""
    choice = cfg.anti_collapse
    if choice not in CHOICES:
        raise ValueError(f"anti_collapse must be one of {CHOICES}, got {choice!r}")
    skip = ring_range(cfg)  # I15: the ring block has its own circular anti-collapse (regularizers/ring.py)
    if choice == "sigreg":
        s = cfg.sigreg
        return [SIGRegTerm(s.weight, s.knots, s.num_proj, skip)], None
    if choice == "vicreg":
        v = cfg.vicreg
        return [VICRegTerm(v.var_weight, v.cov_weight, v.std_target, skip)], None
    if choice == "ema_target":
        e = cfg.ema
        return [], EMATarget(model, e.momentum_start, e.momentum_end, total_steps)
    return [], None
