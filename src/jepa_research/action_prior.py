"""How typical is a block of actions? Statistics of the recorded actions, in the planner's space.

The CEM planner proposes action sequences in blocks of `block` env actions (LeWM: 5 actions of 5 numbers,
flattened time-major to 25 numbers, after the planner's StandardScaler). Here we fit the mean and
covariance of such blocks on the recording and measure a block's Mahalanobis distance to them: about
sqrt(dim) (= 5 for 25 numbers) for a typical recorded block, much larger for a block the robot was never
seen doing. Used by PlanAudit (are failed plans out of distribution?) and by I20 (ActionPrior below, keeps
the planner in distribution; the planner side is src/jepa_research/prior_cem.py).

Leakage: fit on training episodes only. `exclude` takes the planning episodes (whole episodes are dropped),
and the stats record what they were fitted on so a caller can check.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def action_blocks(actions: np.ndarray, episodes: np.ndarray, block: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Non-overlapping blocks of `block` consecutive actions inside each episode, flattened time-major.
    actions (N, d) in recording order, episodes (N,). Blocks with any NaN (episode ends) are dropped.
    Returns (blocks (M, block * d), episode of each block (M,))."""
    actions = np.asarray(actions, np.float64)
    episodes = np.asarray(episodes).reshape(-1)
    if len(actions) != len(episodes):
        raise ValueError(f"actions ({len(actions)}) and episodes ({len(episodes)}) differ in length")
    starts = np.flatnonzero(np.r_[True, episodes[1:] != episodes[:-1]])
    ends = np.r_[starts[1:], len(episodes)]
    out, eps = [], []
    for s, e in zip(starts, ends):
        m = (e - s) // block
        if m == 0:
            continue
        b = actions[s:s + m * block].reshape(m, block * actions.shape[1])
        ok = np.isfinite(b).all(1)
        out.append(b[ok])
        eps.append(np.full(ok.sum(), episodes[s]))
    if not out:
        raise ValueError("no complete action blocks")
    return np.concatenate(out), np.concatenate(eps)


@dataclass
class ActionStats:
    mean: np.ndarray            # (D,)
    prec: np.ndarray            # (D, D) inverse of the (ridged) covariance
    q99: float                  # 99th percentile of the fit blocks' own distances
    n_blocks: int
    fit_episodes: np.ndarray = field(repr=False)
    excluded_episodes: np.ndarray = field(repr=False)

    def mahalanobis(self, blocks) -> np.ndarray:
        """Distance of each block (..., D) to the recorded action distribution."""
        d = np.asarray(blocks, np.float64) - self.mean
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", d, self.prec, d), 0.0))

    @property
    def cov(self) -> np.ndarray:
        """(D, D) the (ridged) covariance the precision was made from."""
        c = np.linalg.inv(self.prec)
        return (c + c.T) / 2


def fit_action_stats(actions: np.ndarray, episodes: np.ndarray, exclude=(), block: int = 5,
                     ridge: float = 1e-3) -> ActionStats:
    """Fit on every complete block of every episode NOT in `exclude` (whole episodes dropped)."""
    blocks, eps = action_blocks(actions, episodes, block)
    excl = np.unique(np.asarray(list(exclude)))
    keep = ~np.isin(eps, excl)
    if keep.sum() < 10 * blocks.shape[1]:
        raise ValueError(f"only {keep.sum()} blocks left to fit {blocks.shape[1]}-d action statistics")
    x = blocks[keep]
    mean = x.mean(0)
    cov = np.cov(x, rowvar=False) + ridge * np.eye(x.shape[1])
    prec = np.linalg.inv(cov)
    st = ActionStats(mean, prec, 0.0, int(len(x)), np.unique(eps[keep]), excl)
    st.q99 = float(np.quantile(st.mahalanobis(x), 0.99))
    if np.isin(st.fit_episodes, excl).any():  # cannot happen; guards future edits
        raise AssertionError("action statistics were fitted on an excluded episode")
    return st


def check_no_leak(stats: ActionStats, planning_episodes) -> None:
    """Refuse statistics fitted on any episode the planner is scored on (I20: a prior that has seen the
    expert's actions for the test starts would hand the planner the answer)."""
    p = np.unique(np.asarray(list(planning_episodes)).reshape(-1))
    bad = np.intersect1d(stats.fit_episodes, p)
    if len(bad):
        raise ValueError(f"action statistics were fitted on {len(bad)} of the {len(p)} planning episodes "
                         f"(e.g. {bad[:5].tolist()}): fit them with exclude=<the planning episodes>")


class ActionPrior:
    """The recorded action blocks as a Gaussian, in the planner's normalised space, for I20.

    penalty(): squared Mahalanobis distance per block divided by the block size D, averaged over the plan's
    blocks. It is 0 at the data mean and about 1 for a typical recorded block if the blocks were Gaussian
    (E[d^2] = D); on the cube recording expert blocks sit near d = 4 (0.64) and CEM's plans near d = 10 (4).
    Squared because d^2 / 2 is the negative log-likelihood of the Gaussian: model cost + w * penalty is then
    "goal cost minus w * log p(actions)", a MAP-style trade-off with one knob.
    std, corr_chol: per-number spread and the Cholesky factor of the correlation matrix, for in-distribution
    sampling (diag(std) @ corr_chol @ eps has covariance exactly cov)."""

    def __init__(self, stats: ActionStats, planning_episodes):
        if planning_episodes is None:
            raise ValueError("ActionPrior needs the planning episodes, to check the statistics never saw them")
        check_no_leak(stats, planning_episodes)
        self.stats = stats
        self.mean = np.asarray(stats.mean, np.float64)
        self.prec = np.asarray(stats.prec, np.float64)
        cov = stats.cov
        self.std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(self.std, self.std)
        self.corr_chol = np.linalg.cholesky((corr + corr.T) / 2)
        self.dim = len(self.mean)
        self._cache = {}

    def tensors(self, device, dtype=None):
        """mean, prec, std, corr_chol as torch tensors (float32 unless dtype), cached per device/dtype."""
        import torch

        dtype = dtype or torch.float32
        key = (str(device), dtype)
        if key not in self._cache:
            self._cache[key] = tuple(torch.as_tensor(a, dtype=dtype, device=device)
                                     for a in (self.mean, self.prec, self.std, self.corr_chol))
        return self._cache[key]

    def penalty(self, plans):
        """plans (..., H, D) torch -> (...,): mean over the H blocks of d^2 / D."""
        import torch

        if plans.shape[-1] != self.dim:
            raise ValueError(f"plans have {plans.shape[-1]} numbers per block, the action statistics {self.dim}")
        mean, prec, _, _ = self.tensors(plans.device, torch.float32)
        d = plans.float() - mean
        d2 = torch.einsum("...i,ij,...j->...", d, prec, d).clamp_min(0.0)
        return (d2 / self.dim).mean(-1)
