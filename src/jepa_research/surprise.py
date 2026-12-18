"""I02 "real surprise": learn harder from clips where the world really changed.

Intuition (docs/ideas/I02-reality-surprise.md): you remember the moment the glass
slipped, not the 10,000 uneventful seconds before it. The brain raises plasticity
at surprising events (dopamine / norepinephrine). In OGBench Cube most clips show
only the arm moving; the rare clips where the cube itself moves are exactly what an
encoder learns to ignore (partial collapse).

The surprise here is measured from REALITY, not from the model's own error (as in
Curious Replay). A model that ignores the cube is never surprised by the cube, so
its own error can't flag those clips; the simulator's record of the cube can.

How:
  1. Once, before training: per env step, how much the chosen state columns change
     (each column scaled by the spread of its per-step changes, so position and
     rotation are comparable). Changes across an episode boundary don't count.
     A quaternion and its negative are the same rotation, so sign flips don't count.
  2. Per clip: the summed change over the env steps the clip spans.
  3. Weight: 1 + boost * min(score / q, 1), with q the score's `ref_quantile`
     (default 90th percentile). Static clips weigh 1; clips with at least typical
     "eventful" change weigh 1 + boost.
  4. In training, the prediction loss of each clip is multiplied by its weight,
     renormalized to mean 1 within the batch, so the overall learning-rate scale is
     unchanged. SIGReg and other terms stay unweighted: weighting the statistics test
     would distort the distribution it matches.

The state columns are used ONLY to weight the loss, never as an input or a target.
On real robots this would need a non-privileged change signal (e.g. pixel change
away from the arm); this is the clean, upper-bound version for the study.
"""

from __future__ import annotations

import numpy as np
import torch


def _step_changes(x: np.ndarray, is_quat: bool) -> np.ndarray:
    """|x[t+1] - x[t]| per step (length n-1). Quaternions: sign-invariant."""
    x = x.reshape(len(x), -1).astype(np.float64)
    d = np.linalg.norm(x[1:] - x[:-1], axis=1)
    if is_quat:
        d = np.minimum(d, np.linalg.norm(x[1:] + x[:-1], axis=1))
    return d


def step_change_magnitude(columns: dict[str, np.ndarray], ep_offsets: np.ndarray) -> np.ndarray:
    """Per env step t (length n-1): combined change t -> t+1 over all columns, each
    scaled by the std of its within-episode per-step changes. 0 across episode ends."""
    n = len(next(iter(columns.values())))
    crosses = np.zeros(n - 1, dtype=bool)
    starts = np.asarray(ep_offsets, dtype=np.int64)
    starts = starts[(starts > 0) & (starts < n)]
    crosses[starts - 1] = True  # step (start-1) -> start crosses into a new episode

    total = np.zeros(n - 1)
    for name, x in columns.items():
        d = _step_changes(np.asarray(x), name.endswith("quat"))
        d[crosses] = 0.0
        d = np.nan_to_num(d, nan=0.0)
        valid = d[~crosses]
        scale = valid.std() if valid.size and valid.std() > 0 else 1.0
        total += (d / scale) ** 2
    return np.sqrt(total)


def clip_scores(step_mag: np.ndarray, offsets: np.ndarray, clip_indices, span: int) -> np.ndarray:
    """Summed change over the span - 1 steps inside each clip (episode, start)."""
    c = np.concatenate([[0.0], np.cumsum(step_mag)])
    ci = np.asarray(clip_indices, dtype=np.int64)
    g = np.asarray(offsets, dtype=np.int64)[ci[:, 0]] + ci[:, 1]
    return c[g + span - 1] - c[g]


def clip_weights(scores: np.ndarray, boost: float, ref_quantile: float = 0.9) -> np.ndarray:
    q = np.quantile(scores, ref_quantile)
    if q <= 0:  # (almost) nothing ever changes: no reweighting
        return np.ones(len(scores), dtype=np.float32)
    return (1.0 + boost * np.minimum(scores / q, 1.0)).astype(np.float32)


class WeightedClips(torch.utils.data.Dataset):
    """Adds `clip_weight` (a float) to every item of a clip dataset."""

    def __init__(self, dataset, weights: np.ndarray):
        assert len(weights) == len(dataset)
        self.dataset, self.weights = dataset, torch.as_tensor(weights)
        self.clip_indices = dataset.clip_indices

    def __getattr__(self, name: str):
        """Unknown attributes (frame_rows, which the eval's clip_states reads) are the wrapped dataset's.
        `dataset` is guarded so unpickling in a DataLoader worker can't recurse."""
        if name == "dataset" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __len__(self) -> int:
        return len(self.dataset)

    def get_dim(self, col: str) -> int:
        return self.dataset.get_dim(col)

    def __getitem__(self, idx: int) -> dict:
        item = self.dataset[idx]
        item["clip_weight"] = self.weights[idx]
        return item


def add_surprise_weights(dataset, cfg):
    """Wrap a LeWM/swm clip dataset (or FrameClips) with real-change clip weights."""
    s = cfg.surprise
    if not s.columns:
        raise ValueError("surprise.enabled needs surprise.columns (state columns that measure real change)")
    base = getattr(dataset, "base", dataset)  # FrameClips wraps swm's HDF5Dataset
    cols = {c: base.get_col_data(c) for c in s.columns}
    mag = step_change_magnitude(cols, base.offsets)
    scores = clip_scores(mag, base.offsets, dataset.clip_indices, base.span)
    w = clip_weights(scores, s.boost, s.ref_quantile)
    print(
        f"[surprise] {len(w)} clips; weight mean {w.mean():.2f}, "
        f"{(scores > 0).mean():.0%} with any change, {(w >= 1 + s.boost - 1e-6).mean():.0%} at max weight",
        flush=True,
    )
    return WeightedClips(dataset, w)


def weighted_pred_loss(pred_emb: torch.Tensor, tgt_emb: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Per-clip MSE, weighted, weights renormalized to mean 1 in the batch."""
    per_clip = (pred_emb - tgt_emb).pow(2).flatten(1).mean(1)
    w = weight.to(per_clip.dtype)
    return (per_clip * (w / w.mean())).mean()
