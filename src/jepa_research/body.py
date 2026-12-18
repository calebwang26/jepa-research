"""I17 body targets: the robot's own proprioception, added to every clip when it is needed.

Design and why: docs/ideas/I17-body-and-contact.md.

Two switches read these (both off by default):
  streams.body.enabled         the body block's forward model and readout (regularizers/body.py)
  predictor.contact_gate.enabled  the contact head's BCE target (contact_gate.py)
When neither is on, load_dataset never calls this module and batches are unchanged.

What a clip gains (T = frames in the clip, one row per kept frame, same rows as the pixels):
  body     (T, 7) float32  standardised [effector x, y, z, cos 2*yaw, sin 2*yaw, gripper opening, contact]
  contact  (T,)   float32  raw gripper contact in [0, 1] (OGBench: |pad contact force| / 50, clipped)

Why these columns: they are what a robot knows about ITS OWN body (joint encoders, gripper
sensor). Nothing here is cube state. The effector yaw enters as cos/sin of TWICE the angle:
the two-finger gripper looks the same every 180 degrees, so the plain angle cannot be read
from pixels (the eval's gripper probes use the same 2x; evaluation.probe_targets).

Standardisation: each of the 7 features is z-scored with its mean and std over every row of
the recording (like LeWM's own column normaliser, which also uses the whole file), so every
feature counts about the same in the mean squared error and the loss reads ~1 for a head
that knows nothing.
"""

from __future__ import annotations

import numpy as np
import torch
from omegaconf import DictConfig

# Cube (OGBench manipspace) column names in the LeWM h5. Dims: 3, 1, 1, 1.
POS, YAW, OPEN, CONTACT = ("proprio_effector_pos", "proprio_effector_yaw",
                           "proprio_gripper_opening", "proprio_gripper_contact")
COLUMNS = (POS, YAW, OPEN, CONTACT)
FEATURES = ("eff_x", "eff_y", "eff_z", "eff_yaw_cos2x", "eff_yaw_sin2x", "gripper_open", "contact")
N_FEATURES = len(FEATURES)


def needs_body(cfg: DictConfig) -> bool:
    """True if any switch reads the body targets."""
    st, pr = cfg.get("streams") or {}, cfg.get("predictor") or {}
    body = bool(st.get("body") and st.body.get("enabled"))
    gate = bool(pr.get("contact_gate") and pr.contact_gate.get("enabled"))
    return body or gate


def body_features(pos, yaw, opening, contact) -> np.ndarray:
    """Raw per-row columns -> (N, 7) unstandardised features (see FEATURES)."""
    pos = np.asarray(pos, np.float64).reshape(len(pos), 3)
    yaw = np.asarray(yaw, np.float64).reshape(-1)
    return np.concatenate([
        pos,
        np.cos(2 * yaw)[:, None], np.sin(2 * yaw)[:, None],
        np.asarray(opening, np.float64).reshape(-1, 1),
        np.asarray(contact, np.float64).reshape(-1, 1),
    ], axis=1)


def standardise(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.nanmean(feats, axis=0)
    std = np.nanstd(feats, axis=0)
    std = np.where(std > 1e-6, std, 1.0)  # a constant feature stays 0, never divides by ~0
    return ((feats - mean) / std).astype(np.float32), mean, std


def h5_base(ds):
    """The stable-worldmodel HDF5Dataset under any of our wrappers (FrameClips.base, WeightedClips.dataset)."""
    seen = 0
    while not (hasattr(ds, "get_col_data") and hasattr(ds, "offsets")):
        nxt = getattr(ds, "base", None) or getattr(ds, "dataset", None)
        if nxt is None or seen > 8:
            raise TypeError(f"no stable-worldmodel dataset under {type(ds).__name__}")
        ds, seen = nxt, seen + 1
    return ds


class BodyClips(torch.utils.data.Dataset):
    # Anything else (frame_rows, later_step, base, ... that the eval reads) is the wrapped dataset's:
    # see __getattr__.
    """Adds `body` (T, 7) and `contact` (T,) to every item of a clip dataset.

    The rows are the clip's kept frames: offset[ep] + start + k * frameskip, k = 0..num_steps-1,
    the same rows stable-worldmodel subsamples every non-action column at."""

    def __init__(self, dataset, body: np.ndarray, contact: np.ndarray):
        self.dataset = dataset
        b = h5_base(dataset)
        self.offsets, self.frameskip, self.num_steps = np.asarray(b.offsets), int(b.frameskip), int(b.num_steps)
        self.body = torch.from_numpy(np.ascontiguousarray(body, np.float32))
        self.contact = torch.from_numpy(np.ascontiguousarray(contact, np.float32).reshape(-1))
        self.clip_indices = dataset.clip_indices

    def __getattr__(self, name: str):
        """Delegate unknown attributes to the wrapped dataset (FrameClips.frame_rows for the eval's
        clip_states, ...). Only called for names not found normally; `dataset` itself is guarded so
        unpickling in a DataLoader worker (before __init__ state is restored) can't recurse."""
        if name == "dataset" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __len__(self) -> int:
        return len(self.dataset)

    def get_dim(self, col: str) -> int:
        return self.dataset.get_dim(col)

    def rows(self, idx: int) -> np.ndarray:
        ep, start = self.clip_indices[idx]
        return int(self.offsets[ep]) + int(start) + self.frameskip * np.arange(self.num_steps)

    def __getitem__(self, idx: int) -> dict:
        item = self.dataset[idx]
        r = torch.from_numpy(self.rows(idx))
        item["body"] = self.body[r]
        item["contact"] = self.contact[r]
        return item


def add_body_targets(dataset):
    """Wrap a clip dataset (swm's, FrameClips, WeightedClips) with standardised body targets."""
    base = h5_base(dataset)
    have = set(base.h5_file.keys()) if getattr(base, "h5_file", None) is not None else None
    try:
        cols = {c: base.get_col_data(c) for c in COLUMNS}
    except KeyError as e:
        raise ValueError(f"streams.body / predictor.contact_gate need the proprio columns {COLUMNS} in the "
                         f"recording (Cube has them); missing {e}" + (f"; file has {sorted(have)}" if have else "")) from e
    raw = body_features(cols[POS], cols[YAW], cols[OPEN], cols[CONTACT])
    body, mean, std = standardise(raw)
    contact = np.clip(np.nan_to_num(np.asarray(cols[CONTACT], np.float64).reshape(-1)), 0.0, 1.0)
    bad = int((~np.isfinite(raw)).any(axis=1).sum())
    print("[body] " + ", ".join(f"{n} {m:.3g}+-{s:.3g}" for n, m, s in zip(FEATURES, mean, std))
          + f"; contact > 0.5 in {(contact > 0.5).mean():.1%} of rows"
          + f"; {bad} rows with a NaN feature (kept as NaN, skipped by the loss)", flush=True)
    return BodyClips(dataset, body, contact)
