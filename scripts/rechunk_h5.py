"""Rewrite a stable-worldmodel HDF5 dataset so `pixels` is stored one frame per chunk.

Why: the published files store pixels in chunks of 100 frames. HDF5 can only
decompress whole chunks, so reading the 4 frames a training clip needs means
decompressing 100-200 frames. With one-frame chunks a clip decompresses exactly
the frames it uses (measured on Cube: 0.4 ms instead of 10-16 ms per clip).

Every other dataset and all attributes are copied unchanged. Pixel bytes are
identical; only the storage layout changes. Size: Cube went from 102 GB to
74 GB (2,010,000 frames in 9.3 min on a c6id.4xlarge).

Usage:
  python scripts/rechunk_h5.py SRC.h5 DST.h5 [--block 2000] [--check 200]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import h5py
import hdf5plugin
import numpy as np

BLOSC_ID = 32001
BLOSC_NAMES = {0: "blosclz", 1: "lz4", 2: "lz4hc", 4: "zlib", 5: "zstd"}


def blosc_like(src: h5py.Dataset) -> dict:
    """Blosc settings matching the source's compressor, level and shuffle."""
    opts = src._filters.get(str(BLOSC_ID)) or src._filters.get(BLOSC_ID)
    if opts and len(opts) >= 7:
        clevel, shuffle, comp = opts[4], opts[5], opts[6]
        return hdf5plugin.Blosc(cname=BLOSC_NAMES.get(comp, "lz4"), clevel=clevel, shuffle=shuffle)
    return hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE)


def rechunk(src_path: str, dst_path: str, key: str = "pixels", block: int = 2000, log=print) -> None:
    tmp = dst_path + ".tmp"
    with h5py.File(src_path, "r") as src, h5py.File(tmp, "w") as dst:
        dst.attrs.update(dict(src.attrs))
        for name in src:
            if name != key:
                src.copy(src[name], dst, name=name)  # keeps dtype, chunks, filters, attrs
        px = src[key]
        n, frame = px.shape[0], px.shape[1:]
        out = dst.create_dataset(key, shape=px.shape, dtype=px.dtype, chunks=(1, *frame), **blosc_like(px))
        out.attrs.update(dict(px.attrs))
        t0 = time.time()
        for s in range(0, n, block):
            out[s : s + block] = px[s : s + block]
            done = min(s + block, n)
            if done == n or (s // block) % 50 == 0:
                rate = done / max(time.time() - t0, 1e-9)
                log(f"{done}/{n} frames, {rate:.0f} frames/s, eta {(n - done) / max(rate, 1e-9) / 60:.1f} min")
    os.replace(tmp, dst_path)


def check(src_path: str, dst_path: str, key: str = "pixels", n: int = 200, seed: int = 0) -> None:
    """Every dataset has the same shape/dtype; sampled pixel frames and all
    non-pixel data are byte-identical."""
    rng = np.random.default_rng(seed)
    with h5py.File(src_path, "r") as a, h5py.File(dst_path, "r") as b:
        assert set(a) == set(b), (set(a) ^ set(b))
        assert dict(a.attrs).keys() == dict(b.attrs).keys()
        for name in a:
            assert a[name].shape == b[name].shape and a[name].dtype == b[name].dtype, name
            if name != key:
                x, y = a[name][:], b[name][:]
                # NaN marks episode ends in float columns (e.g. action): NaN == NaN here
                assert np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"), name
        assert b[key].chunks[0] == 1
        for i in rng.integers(0, a[key].shape[0], size=n):
            assert np.array_equal(a[key][i], b[key][i]), f"frame {i}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--key", default="pixels")
    ap.add_argument("--block", type=int, default=2000, help="frames copied per step (RAM: block x frame bytes)")
    ap.add_argument("--check", type=int, default=200, help="random frames compared after writing (0 = skip)")
    a = ap.parse_args(argv)
    if os.path.abspath(a.src) == os.path.abspath(a.dst):
        sys.exit("dst must differ from src")
    t = time.time()
    rechunk(a.src, a.dst, a.key, a.block)
    print(f"wrote {a.dst} ({os.path.getsize(a.dst) / 1e9:.1f} GB) in {(time.time() - t) / 60:.1f} min")
    if a.check:
        check(a.src, a.dst, a.key, a.check)
        print(f"check passed: all non-pixel data equal, {a.check} random frames equal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
