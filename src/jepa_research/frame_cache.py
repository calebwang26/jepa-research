"""A flat, uncompressed copy of the h5 frames one job needs (reader side).

Why: the recording keeps 2M frames of 224x224x3 uint8 in compressed, one-frame chunks. Reading the
~100k frames a proposal head is trained on means decompressing every one of them, and that took ~75 min
per arm, the same frames each time. A frame cache decodes them ONCE (another process builds it) into a
raw memory-mapped file; every arm then reads them back at disk speed.

Format, in a directory D (built elsewhere, read here):
  D/rows.npy    sorted, unique int64 h5 row indices
  D/frames.u8   raw uint8, shape (len(rows), 224, 224, 3), in the order of rows.npy
  D/DONE        exists only once frames.u8 is complete (a half-written cache is refused)

FrameCache(D)[rows] returns the frames of any int rows (any order, repeats allowed), exactly what
h5["pixels"][rows] would, so it can stand in for the h5 dataset (evaluation.encode_frames_h5(pixels=...)).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FRAME_SHAPE = (224, 224, 3)


class FrameCache:
    def __init__(self, directory, frame_shape=FRAME_SHAPE):
        d = Path(directory).expanduser()
        if not (d / "DONE").exists():
            raise FileNotFoundError(f"frame cache {d} has no DONE marker: it is missing or still being written")
        self.dir = d
        self.rows = np.load(d / "rows.npy").astype(np.int64)
        if self.rows.ndim != 1 or (len(self.rows) > 1 and not (np.diff(self.rows) > 0).all()):
            raise ValueError(f"{d / 'rows.npy'} must be sorted, unique, 1-d row indices")
        self.frame_shape = tuple(int(s) for s in frame_shape)
        want = len(self.rows) * int(np.prod(self.frame_shape))
        got = (d / "frames.u8").stat().st_size
        if got != want:
            raise ValueError(f"{d / 'frames.u8'} has {got} bytes; {len(self.rows)} frames of {self.frame_shape} "
                             f"need {want}")
        self.frames = np.memmap(d / "frames.u8", dtype=np.uint8, mode="r",
                                shape=(len(self.rows), *self.frame_shape)) if len(self.rows) else \
            np.zeros((0, *self.frame_shape), np.uint8)

    def __len__(self) -> int:
        return len(self.rows)

    def positions(self, rows) -> np.ndarray:
        """Where each h5 row sits in the cache; KeyError naming a few rows the cache does not hold."""
        r = np.asarray(rows, dtype=np.int64).reshape(-1)
        pos = np.searchsorted(self.rows, r)
        ok = pos < len(self.rows)
        ok[ok] = self.rows[pos[ok]] == r[ok]
        if not ok.all():
            miss = np.unique(r[~ok])
            raise KeyError(f"{len(miss)} rows are not in the frame cache {self.dir} (e.g. {miss[:5].tolist()}); "
                           "build it from the same rows (scripts/diag/frame_cache_rows.py)")
        return pos

    def __getitem__(self, rows) -> np.ndarray:
        r = np.asarray(rows, dtype=np.int64)
        pos = self.positions(r)
        return np.asarray(self.frames[pos]).reshape(*r.shape, *self.frame_shape)
