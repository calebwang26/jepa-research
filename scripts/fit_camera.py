"""Check (and if needed re-fit) the camera matrix P that I07's fovea uses, on the recording itself.

Why: the fovea centres a crop on the robot's hand by projecting its 3-D position into the image
with P. configs/cube.yaml ships P computed from the simulator's camera (pos, axes, field of view).
This script checks it against the real frames: it finds the red cube in ~3000 sampled frames
(pixels with R > 120, G < 60, B < 60; at least 15 of them), takes the centroid, and compares it
with privileged_block_0_pos projected by P. It also fits a fresh P from those pairs (the direct
linear transform: 12 unknowns, solved by SVD) and reports both errors.

Expect a few px for the configured P: the mask misses the cube's brightly lit top face, so the
red centroid sits below the cube's true centre (seen on renders: ~3 px). A fitted P absorbs that
bias, so it scores lower on centroids but is aimed at the red pixels, not at the 3-D point.

    python scripts/fit_camera.py --h5 /scratch/cube_single_expert.h5 [--n 3000] [--write fitted.yaml]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def red_centroids(frames: np.ndarray, min_px: int = 15):
    """frames (n, H, W, 3) uint8 -> centroids (n, 2) in pixels (pixel centres at i + 0.5), and
    a mask of the frames where at least min_px red pixels were found."""
    f = frames.astype(np.int16)
    red = (f[..., 0] > 120) & (f[..., 1] < 60) & (f[..., 2] < 60)
    count = red.sum((1, 2))
    H, W = red.shape[1:]
    xs, ys = np.arange(W) + 0.5, np.arange(H) + 0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = (red.sum(1) * xs).sum(1) / count
        cy = (red.sum(2) * ys).sum(1) / count
    return np.stack([cx, cy], 1), count >= min_px


def fit_dlt(xyz: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """P (3x4, scaled so P[2, 3] = 1) with uv ~ P [xyz, 1], least squares on the DLT equations.
    Points are normalised first (Hartley) so the SVD is well conditioned."""
    xyz, uv = np.asarray(xyz, float), np.asarray(uv, float)

    def norm(p):
        c = p.mean(0)
        s = np.sqrt(p.shape[1]) / np.sqrt(((p - c) ** 2).sum(1)).mean()
        T = np.eye(p.shape[1] + 1)
        T[:-1, :-1] *= s
        T[:-1, -1] = -s * c
        return (np.c_[p, np.ones(len(p))] @ T.T), T

    X, TX = norm(xyz)
    U, TU = norm(uv)
    rows = []
    for (x, y, z, w), (u, v, _) in zip(X, U):
        p = [x, y, z, w]
        rows.append([*p, 0, 0, 0, 0, *(-u * np.array(p))])
        rows.append([0, 0, 0, 0, *p, *(-v * np.array(p))])
    _, _, vt = np.linalg.svd(np.array(rows))
    Pn = vt[-1].reshape(3, 4)
    P = np.linalg.inv(TU) @ Pn @ TX
    return P / P[2, 3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default=str(ROOT / "configs" / "cube.yaml"))
    ap.add_argument("--write", help="also write the fitted P to this yaml file")
    args = ap.parse_args()

    import h5py
    import hdf5plugin  # noqa: F401
    from omegaconf import OmegaConf

    from jepa_research.fovea import project

    with h5py.File(Path(args.h5).expanduser(), "r") as f:
        n = len(f["privileged_block_0_pos"])
        rows = np.sort(np.random.default_rng(args.seed).choice(n, size=min(args.n, n), replace=False))
        frames = np.stack([f["pixels"][r] for r in rows])
        xyz = f["privileged_block_0_pos"][:][rows][:, :3]
    uv, ok = red_centroids(frames)
    print(f"[camera] {ok.sum()} of {len(rows)} frames show the red cube (>= 15 px)")
    xyz, uv = xyz[ok], uv[ok]

    P_cfg = np.array(OmegaConf.load(args.config).data.fovea.P, float)
    P_fit = fit_dlt(xyz, uv)
    for name, P in (("configured (analytic)", P_cfg), ("fitted (DLT)", P_fit)):
        err = np.linalg.norm(project(P, xyz) - uv, axis=1)
        bias = (project(P, xyz) - uv).mean(0)
        print(f"[camera] {name}: median {np.median(err):.2f} px, 90th pct {np.percentile(err, 90):.2f} px, "
              f"mean offset (u, v) ({bias[0]:+.2f}, {bias[1]:+.2f}) px")
    np.set_printoptions(precision=10, suppress=True)
    print("[camera] fitted P:\n" + repr(P_fit))
    if args.write:
        OmegaConf.save(OmegaConf.create({"P": P_fit.tolist()}), args.write)
        print(f"[camera] wrote {args.write}")


if __name__ == "__main__":
    main()
