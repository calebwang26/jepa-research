"""How typical is a block of actions? Statistics of the recorded actions, in the planner's space.

The CEM planner proposes action sequences in blocks of `block` env actions (LeWM: 5 actions of 5 numbers,
flattened time-major to 25 numbers, after the planner's StandardScaler). Here we fit the mean and
covariance of such blocks on the recording and measure a block's Mahalanobis distance to them: about
sqrt(dim) (= 5 for 25 numbers) for a typical recorded block, much larger for a block the robot was never
seen doing. Used by PlanAudit (are failed plans out of distribution?) and meant for I20 (keep the planner
in distribution).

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
