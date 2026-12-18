"""I13 phase 2: a distractor drawn onto every frame, to test whether a note drops the useless.

Every test so far measures what a note keeps. This one measures what it throws away: a small
coloured square that has nothing to do with the task. A good note should NOT carry it, while
the cube's position and turn stay readable. Three kinds, chosen to tempt different losses:

  fixed    one square per episode, place and colour drawn per episode, constant within it.
           Slow and uncontrollable: what a slowness block would latch onto.
  drift    the same square moving in a straight line at constant speed and bouncing off the
           edges of its region, independent of the actions. Predictable but uncontrollable:
           what a prediction loss wants to keep.
  flicker  place and colour redrawn every frame. Unpredictable: plain JEPA should already
           drop it (the sanity arm).

Placement: the square lies entirely inside `region` (fractions of the frame, x0 y0 x1 y1),
by default the bottom band of the frame [0, 0.85, 1, 1]: the near edge of the table, away from
the arm, which always enters from the top. Measured on the Cube data (2026-12-18, eval box):
no cube or gripper pixel lies below y = 0.82 in any of the 2M frames, so the square never covers them.

Deterministic: everything is a function of (data_seed, episode, step in the episode), so every
worker, epoch and resumed run draws the same pixels, and the later frame (streams.prog) and
sleep clips get the same episode's square. Drawn on the raw uint8 frame, after the read and
before normalisation. Ground truth per frame: centre xy (0..1 of the frame) and rgb (0..1).
"""

from __future__ import annotations

import numpy as np
import torch
from omegaconf import DictConfig
from torchvision import tv_tensors

MODES = ("none", "fixed", "drift", "flicker")
SUFFIX = {"fixed": "-dfixed", "drift": "-ddrift", "flicker": "-dflicker"}
_TAG = 0x5D15  # keeps these draws apart from any other generator seeded with data_seed


def run_suffix(cfg: DictConfig) -> str:
    d = cfg.data.get("distractor")
    return SUFFIX.get(d.mode, "") if d else ""


def _reflect(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Position on a line that bounces between lo and hi (a triangle wave)."""
    span = hi - lo
    if span <= 0:
        return np.full_like(x, lo)
    u = np.mod(x - lo, 2 * span)
    return lo + np.where(u <= span, u, 2 * span - u)


class Distractor:
    def __init__(self, mode: str, seed: int, size: float = 16 / 224, region=(0.0, 0.85, 1.0, 1.0),
                 speed: float = 0.01):
        if mode not in MODES:
            raise ValueError(f"data.distractor.mode must be one of {MODES}, got {mode!r}")
        x0, y0, x1, y1 = (float(v) for v in region)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and size <= min(x1 - x0, y1 - y0)):
            raise ValueError(f"distractor region {region} must lie in [0, 1] and fit a square of side {size}")
        self.mode, self.seed, self.size, self.speed = mode, int(seed), float(size), float(speed)
        # range of the square's CENTRE: the whole square stays inside the region
        h = self.size / 2
        self.lo = np.array([x0 + h, y0 + h])
        self.hi = np.array([x1 - h, y1 - h])

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "Distractor | None":
        d = cfg.data.get("distractor")
        if not d or d.mode == "none":
            return None
        return cls(d.mode, cfg.data_seed, d.size, tuple(d.region), d.speed)

    def state(self, episode: int, steps) -> tuple[np.ndarray, np.ndarray]:
        """Centre xy (n, 2) in 0..1 and colour rgb (n, 3) in 0..1 for these steps of an
        episode (steps = frame index within the episode, 0-based)."""
        steps = np.asarray(steps, dtype=np.int64).reshape(-1)
        n = len(steps)
        if self.mode == "flicker":
            draws = [np.random.default_rng([self.seed, _TAG, int(episode), int(t)]).random(5) for t in steps]
            u = np.array(draws).reshape(n, 5)
            return self.lo + u[:, :2] * (self.hi - self.lo), u[:, 2:]
        g = np.random.default_rng([self.seed, _TAG, int(episode)])
        start = self.lo + g.random(2) * (self.hi - self.lo)
        rgb = np.broadcast_to(g.random(3), (n, 3)).copy()
        if self.mode == "fixed":
            return np.broadcast_to(start, (n, 2)).copy(), rgb
        angle, speed = g.random() * 2 * np.pi, self.speed * (0.5 + 0.5 * g.random())  # drift
        v = speed * np.array([np.cos(angle), np.sin(angle)])
        xy = np.stack([_reflect(start[i] + v[i] * steps, self.lo[i], self.hi[i]) for i in range(2)], axis=1)
        return xy, rgb

    def draw(self, frames: np.ndarray, xy: np.ndarray, rgb: np.ndarray) -> np.ndarray:
        """Paint the squares onto uint8 frames (n, H, W, C), a copy."""
        out = np.array(frames, copy=True)
        n, H, W = out.shape[:3]
        side = max(1, int(round(self.size * W)))
        for i in range(n):
            cx, cy = xy[i, 0] * W, xy[i, 1] * H
            x, y = int(round(cx - side / 2)), int(round(cy - side / 2))
            x, y = min(max(x, 0), W - side), min(max(y, 0), H - side)
            out[i, y:y + side, x:x + side, :3] = np.round(rgb[i] * 255).astype(np.uint8)
        return out

    def apply(self, frames: np.ndarray, episode: int, steps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """frames (n, H, W, C) uint8 of one episode at these steps -> (painted, xy, rgb)."""
        xy, rgb = self.state(episode, steps)
        return self.draw(frames, xy, rgb), xy.astype(np.float32), rgb.astype(np.float32)


class PlanningOverlay:
    """For planning, where frames come from the simulator and carry no episode index: a
    wrapper for an image transform that paints a square drawn from its own generator on
    every call. Give the observation and the goal transforms different seeds, so they get
    independent squares. stable-worldmodel's policy calls the transform once per image with a
    channel-first uint8 tensor (tv_tensors.Image, C H W); channel-last arrays also work.
    Every call draws anew: inside the planner the square behaves like `flicker` whatever the
    training mode (the policy passes no episode or env index to follow one per episode)."""

    def __init__(self, distractor: Distractor, transform, seed: int = 0):
        self.d, self.transform = distractor, transform
        self.g = np.random.default_rng([distractor.seed, _TAG, 1 << 30, seed])

    def __call__(self, img):
        u = self.g.random(5)
        xy, rgb = self.d.lo + u[:2] * (self.d.hi - self.d.lo), u[2:]
        if torch.is_tensor(img):  # (C, H, W), as the policy passes it
            hwc = img.permute(1, 2, 0).cpu().numpy()
            painted = torch.from_numpy(self.d.draw(hwc[None], xy[None], rgb[None])[0]).permute(2, 0, 1)
            if isinstance(img, tv_tensors.Image):
                painted = tv_tensors.Image(painted)
            return self.transform(painted)
        return self.transform(self.d.draw(np.asarray(img)[None], xy[None], rgb[None])[0])
