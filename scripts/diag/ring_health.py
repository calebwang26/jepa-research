"""Is the compass ring alive on a finished run? (no training)

Two ways the ring can look healthy in the training logs while being dead (PR #57 review):
  1. Clumps. ring/resultant (|m1|) and resultant2 (|m2|) are 0 for any evenly spread phases, but also
     for three clumps at 120 degrees (|m3| = 1) or four at 90 (|m4| = 1): a discrete code reads as
     healthy. Here: |m_k| for k = 1..6 per pair, and a 12-bin phase histogram per pair.
  2. Idle turning. theta = 0 with a static per-clip ring satisfies every loss. Here: theta_abs and
     theta_zero_frac (as logged in training) on held-out clips, plus how much the ENCODER's ring
     actually turns from one frame to the next (real_turn_abs) and whether the predicted turn tracks
     it (turn_corr = circular correlation of theta with the real per-step turn).
Same held-out clips as the drift eval (val episodes, data_seed + 2). Eval mode throughout.

  python scripts/diag/ring_health.py --run /scratch/outputs/cube-sigreg-none-ring-s0 --clips 512 --out ring.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--clips", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--bins", type=int, default=12)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from omegaconf import OmegaConf

    import jepa_research.evaluation as ev
    from jepa_research.data import load_dataset, prepare_pixels
    from jepa_research.regularizers.ring import ring_range

    cfg = OmegaConf.load(Path(a.run) / "config.yaml")
    rr = ring_range(cfg)
    if rr is None:
        raise SystemExit(f"{a.run}: streams.ring is not enabled in config.yaml; nothing to check")
    zero_tol = float(cfg.streams.ring.get("zero_tol", 0.01))
    dev = torch.device(a.device)
    ckpt = ev.pick_checkpoint(Path(a.run))
    model, _ = ev.load_model(str(ckpt), dev)
    if not hasattr(model, "ring_theta"):
        raise SystemExit(f"{ckpt}: the loaded model has no ring (expected a RingJEPA)")
    lo, hi = model.ring_lo, model.ring_hi
    base = load_dataset(cfg)
    idx = ev.drift_clip_indices(base, ev.val_episodes(base, cfg), a.clips, cfg.data_seed + 2)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(base, idx.tolist()), batch_size=a.batch,
                                         shuffle=False, num_workers=int(cfg.loader.num_workers))
    phases, thetas, turns = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            px = batch["pixels"].to(dev)
            px = prepare_pixels(px, int(cfg.img_size)) if px.dtype == torch.uint8 else px
            act = torch.nan_to_num(batch["action"].to(dev).float(), 0.0)
            inf = {"pixels": px, "action": act}
            if "fovea_xy" in batch:
                inf["fovea_xy"] = batch["fovea_xy"].to(dev)
            inf = model.encode(inf)
            emb, act_emb = inf["emb"].float(), inf["act_emb"]
            u = emb[..., lo:hi].unflatten(-1, (-1, 2))                       # (B, T, K, 2)
            ph = torch.atan2(u[..., 1], u[..., 0])                            # (B, T, K)
            th = model.ring_theta(emb[:, :-1], act_emb[:, :-1]).float()       # turn predicted for t -> t+1
            phases.append(ph.cpu().numpy())
            thetas.append(th.cpu().numpy())
            turns.append(wrap((ph[:, 1:] - ph[:, :-1]).cpu().numpy()))       # the encoder's real turn
    ph = np.concatenate(phases)                     # (N, T, K)
    th = np.concatenate(thetas)                     # (N, T-1, K)
    rt = np.concatenate(turns)                      # (N, T-1, K)
    K = ph.shape[-1]
    flat = ph.reshape(-1, K)
    pairs = []
    for k in range(K):
        p = flat[:, k]
        mk = {f"m{j}": float(abs(np.exp(1j * j * p).mean())) for j in range(1, 7)}
        hist = np.histogram(p, bins=a.bins, range=(-np.pi, np.pi))[0] / len(p)
        t, r = th[..., k].ravel(), rt[..., k].ravel()
        # circular correlation (Fisher & Lee style, complex form) of predicted vs real turn
        zc = np.exp(1j * t) * np.conj(np.exp(1j * r))
        pairs.append({
            "pair": k, **mk, "max_m3_to_m6": max(mk[f"m{j}"] for j in range(3, 7)),
            "hist": [round(float(h), 3) for h in hist], "hist_max_share": float(hist.max()),
            "theta_abs": float(np.abs(t).mean()), "theta_zero_frac": float((np.abs(t) < zero_tol).mean()),
            "real_turn_abs": float(np.abs(r).mean()), "real_turn_zero_frac": float((np.abs(r) < zero_tol).mean()),
            "turn_err_abs": float(np.abs(wrap(t - r)).mean()), "turn_agree": float(abs(zc.mean())),
            "per_clip_phase_spread": float(1 - np.abs(np.exp(1j * ph[..., k]).mean(1)).mean()),
        })
    agg = lambda key: float(np.mean([q[key] for q in pairs]))
    res = {
        "run": Path(a.run).name, "checkpoint": Path(ckpt).name, "clips": int(ph.shape[0]),
        "frames": int(ph.shape[1]), "pairs": K, "ring": [lo, hi], "zero_tol": zero_tol,
        "uniform_hist_share": 1 / a.bins, "random_mk_floor": 1 / math.sqrt(flat.shape[0]),
        "summary": {k: agg(k) for k in ("m1", "m2", "m3", "m4", "max_m3_to_m6", "hist_max_share", "theta_abs",
                                         "theta_zero_frac", "real_turn_abs", "real_turn_zero_frac",
                                         "turn_err_abs", "turn_agree", "per_clip_phase_spread")},
        "pairs_detail": pairs,
    }
    s = res["summary"]
    print(f"[ring] {res['run']} {K} pairs, {res['clips']} clips x {res['frames']} frames")
    print(f"[ring] spread: |m1| {s['m1']:.3f} |m2| {s['m2']:.3f} |m3| {s['m3']:.3f} |m4| {s['m4']:.3f} "
          f"max|m3..m6| {s['max_m3_to_m6']:.3f}; fullest 30-degree bin {s['hist_max_share']:.3f} (uniform {1 / a.bins:.3f})")
    print(f"[ring] turning: theta_abs {s['theta_abs']:.4f} rad, theta_zero_frac {s['theta_zero_frac']:.3f}; "
          f"encoder's real turn {s['real_turn_abs']:.4f} rad (zero frac {s['real_turn_zero_frac']:.3f}); "
          f"predicted-vs-real agreement {s['turn_agree']:.3f}; within-clip phase spread {s['per_clip_phase_spread']:.4f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
