"""How many slots of the latent actually vary? (problems P1 / P2 in the brief)

Intuition: stack N latents (one per frame) into an N x d matrix. If the model
only really uses 5 directions, the matrix is "flat" in the other d - 5, and its
singular values show it: a few big ones, the rest near zero.

Effective rank (Roy & Vetterli, 2007) turns that into one number:
normalize the singular values to sum to 1 (a probability distribution), take
the entropy, exponentiate. k equally used directions -> exactly k. One
direction -> 1. All d directions equally used -> d.
"""

from __future__ import annotations

import torch


def _as_float64(z: torch.Tensor) -> torch.Tensor:
    if z.ndim != 2:
        raise ValueError(f"expected an (N, d) matrix, got shape {tuple(z.shape)}")
    return z.detach().to("cpu", torch.float64)


def effective_rank(z: torch.Tensor, eps: float = 1e-12) -> float:
    """exp(entropy(singular values / their sum)) of the centered (N, d) matrix."""
    z = _as_float64(z)
    z = z - z.mean(dim=0, keepdim=True)  # we care about variation, not the average
    s = torch.linalg.svdvals(z)
    if s.sum() <= eps:
        return 0.0  # every row identical: total collapse
    p = s / s.sum()
    p = p[p > eps]
    return float(torch.exp(-(p * p.log()).sum()))


def n_components(z: torch.Tensor, frac: float = 0.99) -> int:
    """How many principal directions hold `frac` of the variance of the centered (N, d) matrix."""
    z = _as_float64(z)
    ev = torch.linalg.svdvals(z - z.mean(dim=0, keepdim=True)).pow(2)
    if ev.sum() <= 0:
        return 0
    return int((ev.cumsum(0) / ev.sum() < frac).sum()) + 1


def out_of_span_share(z: torch.Tensor, i: int, frac: float = 0.99) -> float:
    """Share of slot i's variance OUTSIDE the top principal directions (holding `frac` of the
    variance) of all the other slots. ~0: slot i is a blend of what the others already span;
    ~1: it is a new axis."""
    z = _as_float64(z)
    z = z - z.mean(dim=0, keepdim=True)
    others = torch.cat([z[:, :i], z[:, i + 1 :]], dim=1)
    U, s, _ = torch.linalg.svd(others, full_matrices=False)
    ev = s.pow(2)
    k = int((ev.cumsum(0) / ev.sum().clamp_min(1e-300) < frac).sum()) + 1
    zi = z[:, i]
    inside = U[:, :k] @ (U[:, :k].T @ zi)
    return float((zi - inside).pow(2).sum() / zi.pow(2).sum().clamp_min(1e-300))


def slot_std(z: torch.Tensor) -> torch.Tensor:
    """Standard deviation of each slot across the N samples, shape (d,)."""
    return _as_float64(z).std(dim=0)


def dead_slots(z: torch.Tensor, rel_threshold: float = 0.01) -> dict:
    """Count slots whose spread is tiny compared with a typical slot.

    A slot is "dead" if its std is below rel_threshold x the median slot std.
    Relative, not absolute, because SIGReg pushes stds toward 1 while an
    unregularized model can live at any scale.
    """
    std = slot_std(z)
    median = std.median()
    dead = std < rel_threshold * median
    return {
        "n_dead": int(dead.sum()),
        "dead_idx": dead.nonzero().flatten().tolist(),
        "median_std": float(median),
        "min_std": float(std.min()),
        "max_std": float(std.max()),
    }
