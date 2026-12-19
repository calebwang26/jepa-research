"""I14 snap-back: fit a clean-up for the imagined notes of one FROZEN run (src/jepa_research/snapback.py).

    python scripts/snapback_fit.py --run outputs/cube-sigreg-idm-s2 --kind knn
    python scripts/snapback_fit.py --run outputs/cube-sigreg-idm-s2 --kind dae
    python scripts/snapback_fit.py --run outputs/cube-sigreg-idm-s2 --kind resid

Writes <run>/snapback/<kind>.pt (+ .json: settings and a fit report). Then score it with
    python scripts/eval_run.py --run outputs/cube-sigreg-idm-s2 --snapback knn --probe-readers none

No leakage: only TRAINING episodes are used (the trainer's split, same data_seed), minus the
episodes the planner starts from (--plan-episodes / --plan-seed, the eval's defaults, and the
--plan-extra starts of a 600-start pass, the dev split settings are chosen on). So none
of the eval's episodes (probes, drift clips: held-out split; planning: those starts) is ever in a
bank or a training set; the episodes used are saved in the .json and eval_run.py refuses to
score with a clean-up whose episodes overlap its own. The encoder and predictor are loaded
frozen and never changed.
  knn, dae   a bank of real notes: every --stride-th frame of random training episodes, up to
             --bank-size notes. knn uses it directly; dae trains a small denoiser on it.
  resid      the bank too (for diagnostics), plus --resid-clips training clips of
             history + --resid-k frames: the frozen predictor rolls --resid-k steps on its own
             guesses and the corrector learns its error at each step. Each clip is rolled out
             twice, from 1 real note (the planner sees only the current frame) and from
             history real notes (our drift measure). --resid-rounds 2 adds a
             second round in which the rollouts are fed the corrected notes (what it sees at eval).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from jepa_research import evaluation as ev  # noqa: E402
from jepa_research import snapback as sb  # noqa: E402
from jepa_research.distractor import Distractor  # noqa: E402
from jepa_research.fovea import Fovea  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a training run folder (config.yaml + checkpoints/)")
    ap.add_argument("--kind", required=True, choices=sb.KINDS)
    ap.add_argument("--ckpt", help="checkpoint (default: latest epoch, as eval_run.py)")
    ap.add_argument("--h5", help="recording (default: the run's data.dataset.name)")
    ap.add_argument("--out", help="artifact path (default: <run>/snapback/<kind>.pt)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--alpha", type=float, help=f"default strength (defaults {sb.DEFAULT_ALPHA}); eval can override")
    ap.add_argument("--k", type=int, default=sb.DEFAULT_K, help="nearest neighbours (knn clean-up and diagnostics)")
    ap.add_argument("--metric", choices=["l2", "cosine"], default="l2")
    ap.add_argument("--bank-size", type=int, default=50_000)
    ap.add_argument("--stride", type=int, default=5, help="every Nth frame of an episode (5 = one model step)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-episodes", type=int, default=200, help="the eval's planning episodes, kept out of the fit")
    ap.add_argument("--plan-seed", type=int, default=42)
    ap.add_argument("--plan-extra", type=int, default=400,
                    help="also keep out the extra starts of an eval with --plan-extra N (default 400: the dev split)")
    tr = ap.add_argument_group("dae and resid only (a small MLP)")
    tr.add_argument("--hidden", type=int, help="default 512")
    tr.add_argument("--epochs", type=int, help="default 30")
    tr.add_argument("--batch", type=int, help="default 1024")
    tr.add_argument("--lr", type=float, help="default 1e-3")
    rs = ap.add_argument_group("resid only")
    rs.add_argument("--resid-k", type=int, help="rollout steps per clip (default 5, the planner's horizon)")
    rs.add_argument("--resid-clips", type=int, help="training clips (default 10000)")
    rs.add_argument("--resid-rounds", type=int, help="default 2 (round 2 rolls out with the round-1 corrector)")
    rs.add_argument("--clip-batch", type=int, help="default 64")
    rs.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    mlp_opts = {"hidden": 512, "epochs": 30, "batch": 1024, "lr": 1e-3}
    resid_opts = {"resid_k": 5, "resid_clips": 10_000, "resid_rounds": 2, "clip_batch": 64}
    given = lambda opts: [k for k in opts if getattr(a, k) is not None]  # noqa: E731
    flag = lambda k: "--" + k.replace("_", "-")  # noqa: E731
    if a.kind == "knn" and given(mlp_opts):
        ap.error(f"--kind knn trains nothing: {', '.join(map(flag, given(mlp_opts)))} only apply to dae and resid")
    if a.kind != "resid" and given(resid_opts):
        ap.error(f"{', '.join(map(flag, given(resid_opts)))} only apply to --kind resid")
    for k, v in {**mlp_opts, **resid_opts}.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.bank_size < a.k or a.k < 1 or a.stride < 1:
        ap.error("need 1 <= --k <= --bank-size and --stride >= 1")
    if a.alpha is not None and (a.alpha < 0 or (a.kind != "resid" and a.alpha > 1)):
        ap.error("--alpha must be in [0, 1] for knn and dae (a blend), >= 0 for resid")
    if a.resid_k < 1 or a.resid_rounds < 1:
        ap.error("--resid-k and --resid-rounds must be >= 1")
    return a


def main(argv=None):
    a = parse(argv)
    run = Path(a.run)
    cfg = OmegaConf.load(run / "config.yaml")
    if a.h5:
        cfg.data.dataset.name = a.h5
    if cfg.get("surprise"):
        cfg.surprise.enabled = False
    if a.workers is not None:
        cfg.loader.num_workers = a.workers
    device = torch.device(a.device)
    source = a.ckpt or str(ev.pick_checkpoint(run))
    model, info = ev.load_model(source, device)
    h5 = Path(str(cfg.data.dataset.name)).expanduser()
    alpha = a.alpha if a.alpha is not None else sb.DEFAULT_ALPHA[a.kind]
    t0 = time.time()

    from jepa_research.cube_planning import planning_episodes
    from jepa_research.data import load_dataset

    base = load_dataset(cfg)
    held_out = ev.val_episodes(base, cfg)
    plan_eps = planning_episodes(h5, a.plan_episodes, a.plan_seed, extra=a.plan_extra)
    all_train = sb.train_episodes(cfg, base)
    train_eps = np.setdiff1d(all_train, plan_eps)
    print(f"[snapback] {len(train_eps)} training episodes usable ({len(held_out)} held out, "
          f"{len(all_train) - len(train_eps)} more kept out as planning starts)", flush=True)
    bank_eps = sb.pick_bank_episodes(h5, train_eps, a.stride, a.bank_size, a.seed)
    d = ev.encode_frames_h5(model, h5, bank_eps, a.stride, cfg.img_size, device, distractor=Distractor.from_cfg(cfg),
                            fovea=Fovea.from_cfg(cfg))
    z = torch.from_numpy(d["z"])
    if len(z) > a.bank_size:
        z = z[np.sort(np.random.default_rng(a.seed).choice(len(z), a.bank_size, replace=False))]
    print(f"[snapback] bank: {len(z)} real notes from {len(bank_eps)} training episodes ({time.time() - t0:.0f}s)",
          flush=True)
    meta = {"run": str(run.resolve()), "checkpoint": str(Path(info["checkpoint"]).resolve()),
            "checkpoint_sha256": sb.file_sha256(info["checkpoint"]), "bank_episodes": len(bank_eps),
            "train_episodes": len(train_eps), "stride": a.stride, "seed": a.seed,
            "recording": sb.recording_identity(h5), "excluded_planning": {"episodes": a.plan_episodes, "seed": a.plan_seed, "extra": a.plan_extra}}
    fit_eps = set(int(e) for e in bank_eps)
    kw = {"k": a.k, "metric": a.metric}

    if a.kind == "knn":
        snap = sb.KnnSnap(z, alpha, **kw)
        report = {}
    elif a.kind == "dae":
        snap, report = sb.fit_dae(z, alpha, hidden=a.hidden, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed,
                                  device=device, log=lambda s: print(s, flush=True), **kw)
        meta.update(epochs=a.epochs, lr=a.lr, sigmas=list(sb.DAE_SIGMAS))
    else:
        from jepa_research.data import prepare_pixels

        H = cfg.history_size
        dcfg = cfg.copy()
        dcfg.num_preds = a.resid_k
        for block in ("streams.prog",):
            if OmegaConf.select(dcfg, f"{block}.enabled"):
                OmegaConf.update(dcfg, f"{block}.enabled", False)
        long = load_dataset(dcfg)
        idx = ev.drift_clip_indices(long, train_eps, a.resid_clips, a.seed + 7)
        fit_eps |= set(int(e) for e in np.unique(np.asarray(long.clip_indices)[idx, 0]))
        lkw = {"num_workers": cfg.loader.num_workers}
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(long, idx.tolist()), batch_size=a.clip_batch,
                                             shuffle=False, **lkw)
        snap = None
        X, Y, reports = [], [], []
        starts = sorted({1, int(H)})  # real notes a rollout starts from: the planner's 1, the drift measure's H
        for rnd in range(a.resid_rounds):
            t1 = time.time()
            for batch in loader:
                px = batch["pixels"].to(device)
                px = prepare_pixels(px, cfg.img_size) if px.dtype == torch.uint8 else px
                act = torch.nan_to_num(batch["action"].to(device).float(), 0.0)
                e = {"pixels": px, "action": act}
                if "fovea_xy" in batch:  # I07 runs: each frame's crop centre
                    e["fovea_xy"] = batch["fovea_xy"].to(device)
                with torch.no_grad():
                    e = model.encode(e)
                for start in starts:
                    x, y = sb.resid_pairs(model, e["emb"], e["act_emb"], H, a.resid_k, snap, start=start)
                    X.append(x.cpu())
                    Y.append(y.cpu())
            Xc, Yc = torch.cat(X), torch.cat(Y)
            if snap is None:
                snap = sb.ResidSnap(z, alpha, hidden=a.hidden, act_dim=Xc.shape[1] - 2 * z.shape[1], **kw)
            print(f"[snapback] resid round {rnd + 1}: {len(Xc)} (note, error) pairs from {len(idx)} clips "
                  f"({time.time() - t1:.0f}s)", flush=True)
            r = sb.fit_resid(snap, Xc, Yc, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed + rnd,
                             device=device, log=lambda s: print(s, flush=True), set_norm=rnd == 0)
            print(f"[snapback] resid round {rnd + 1}: held-out squared error {r['val_err_sq_before']:.4f} -> "
                  f"{r['val_err_sq_after']:.4f}", flush=True)
            reports.append(r)
        report = {f"round{i + 1}/{k}": v for i, r in enumerate(reports) for k, v in r.items()}
        meta.update(resid_starts=starts, resid_k=a.resid_k, resid_clips=int(len(idx)), resid_rounds=a.resid_rounds, epochs=a.epochs, lr=a.lr)

    leak = fit_eps & (set(int(e) for e in held_out) | set(int(e) for e in plan_eps))
    if leak:  # cannot happen by construction; checked anyway
        raise RuntimeError(f"snap-back fit used {len(leak)} eval episodes, e.g. {sorted(leak)[:5]}")
    meta["fit_episodes"] = sorted(fit_eps)
    snap = snap.to(device).eval().requires_grad_(False)
    out = Path(a.out) if a.out else run / "snapback" / f"{a.kind}.pt"
    meta.update(report=report, seconds=time.time() - t0)
    path = sb.save(snap, out, meta)
    print(f"[snapback] wrote {path} and {path.with_suffix('.json')}")
    print(json.dumps(report, indent=2, default=float))
    return path


if __name__ == "__main__":
    main()
