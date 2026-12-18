"""I21: does a learned first guess help the CEM planner? ("habit proposes, planner refines")

1. Train the proposal head on the run's FROZEN notes (training episodes only; the trainer's 1,000 validation
   episodes are held out), or load it (--head, or <out>/proposal_head.pt from an earlier call).
2. Plan the SAME 200 start rows, all from the validation episodes, per-episode seeding, with:
     blind     the default planner (CEM starts at zeros): the baseline
     init      CEM starts at the head's plan
     only      the head's plan executed with no search (imitation control)
     shuffled  CEM starts at the head's plan for another episode of the batch (episode-specific or average motion?)
     shuffled_goal  CEM starts at the head's plan from the env's own current note but another episode's goal
               note (does the guess use the goal?)
3. Write <out>/proposal_eval.json: success all / must_move / turn_needed per mode, paired won/lost vs blind
   with an exact sign test, and the head's held-out regression error vs a predict-the-mean baseline.
   Resumable: modes already in the json are skipped.

  python scripts/diag/proposal_eval.py --run /scratch/outputs/cube-sigreg-none-s0 \\
      --h5 /scratch/cube_single_expert.h5 --out /scratch/i21/cube-sigreg-none-s0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODES = ("blind", "init", "only", "shuffled", "shuffled_goal")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training run folder (config.yaml + checkpoints/)")
    ap.add_argument("--h5", required=True, help="the recording, e.g. /scratch/cube_single_expert.h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", help="checkpoint (default: latest finished epoch, else resume.pt)")
    ap.add_argument("--head", help="an existing proposal_head.pt (default: <out>/proposal_head.pt, trained if missing)")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--num-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42, help="start-row draw and CEM seed")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--cache-dir", help="planner cache: folder with datasets/<name>.h5 (default: made from --h5)")
    ap.add_argument("--device", default=None)
    # head training
    ap.add_argument("--stride", type=int, default=5, help="encode every Nth row (5 = one model step)")
    ap.add_argument("--max-pairs", type=int, default=200_000, help="cap on training pairs (0 = all)")
    ap.add_argument("--val-pairs", type=int, default=20_000, help="cap on held-out pairs for the regression error")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--head-seed", type=int, default=0)
    a = ap.parse_args(argv)
    bad = [m for m in a.modes.split(",") if m not in MODES]
    if bad:
        ap.error(f"unknown modes {bad}; choose from {MODES}")
    return a


def main(argv=None):
    a = parse(argv)
    import torch
    from omegaconf import OmegaConf

    from jepa_research import evaluation as ev
    from jepa_research.cube_planning import (planner_cache_dir, run_planning, subset_masks, summarize,
                                             write_episodes_csv)
    from jepa_research.data import load_dataset
    from jepa_research.distractor import Distractor
    from jepa_research.fovea import Fovea
    from jepa_research.proposal import load_proposal, paired, train_proposal

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(a.run)
    cfg = OmegaConf.load(run / "config.yaml")
    cfg.data.dataset.name = a.h5
    if cfg.get("surprise"):
        cfg.surprise.enabled = False  # weights only matter for training
    if Distractor.from_cfg(cfg) is not None or Fovea.from_cfg(cfg) is not None:
        sys.exit("proposal_eval: distractor / fovea runs are not supported (the head reads clean, full frames)")
    h5 = Path(a.h5).expanduser()
    t0 = time.time()
    val_eps = ev.val_episodes(load_dataset(cfg), cfg)
    log(f"[i21] {len(val_eps)} validation episodes ({time.time() - t0:.0f}s to index)")

    source = a.ckpt or str(ev.pick_checkpoint(run))
    head_path = Path(a.head) if a.head else out / "proposal_head.pt"
    model, info = ev.load_model(source, device)
    if not head_path.exists():
        t0 = time.time()
        _, meta = train_proposal(model, h5, val_eps, head_path.parent, run_name=cfg.get("run_name") or run.name,
                                 checkpoint=source, img_size=int(cfg.img_size), stride=a.stride,
                                 max_pairs=a.max_pairs or None, val_pairs=a.val_pairs or None, hidden=a.hidden,
                                 depth=a.depth, epochs=a.epochs, seed=a.head_seed, device=device, log=log)
        log(f"[i21] head trained in {time.time() - t0:.0f}s")
    meta = load_proposal(head_path).meta
    if not np.array_equal(np.asarray(meta["excluded_episodes"]), np.asarray(val_eps)):
        sys.exit("proposal_eval: the head's held-out episodes are not this run's validation episodes")
    reg = meta["regression"]["heldout"]
    log(f"[i21] head on held-out episodes: mse {reg['mse']:.3f} vs predict-the-mean {reg['mse_mean_baseline']:.3f} "
        f"(zeros {reg['mse_zero_baseline']:.3f}), r2 {reg['r2_vs_mean']:.3f}")

    if info.get("partial"):  # the planner needs LeWM's weights format
        policy = str(ev.export_weights(model, json.loads((Path(source).parent / "config.json").read_text()),
                                       out / "_weights"))
    else:
        policy = str(Path(source).resolve())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    path = out / "proposal_eval.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res.update({"run": str(run), "checkpoint": source, "head": str(head_path), "num_eval": a.num_eval,
                "seed": a.seed, "seeding": "episode", "start_rows": "validation episodes only",
                "head_regression": meta["regression"], "head_train_pairs": meta["train_pairs"],
                "head_excluded_episodes_n": meta["excluded_episodes_n"],
                "head_excluded_episodes_hash": meta["excluded_episodes_hash"]})
    res.setdefault("modes", {})
    for mode in a.modes.split(","):
        if mode in res["modes"]:
            log(f"[i21] {mode}: already done")
            continue
        t0 = time.time()
        kw = {} if mode == "blind" else {"proposal": str(head_path), "proposal_mode": mode}
        r = run_planning(policy, a.num_eval, a.seed, a.batch, a.cache_dir or planner_cache_dir(h5),
                         dataset_name=h5.stem, log=log, seeding="episode", start_episodes=val_eps, **kw)
        if not np.isin(r["episode"], val_eps).all():
            raise AssertionError("planned a start row outside the validation episodes")
        write_episodes_csv(r, out / f"planning_episodes_{mode}.csv")
        m = summarize(r["success"], r)
        res["modes"][mode] = {
            "success_all": m["plan/all/success"], "success_must_move": m["plan/must_move/success"],
            "success_turn_needed": m["plan/turn_needed/success"], "n_must_move": m["plan/must_move/n"],
            "n_turn_needed": m["plan/turn_needed/n"], "seconds": time.time() - t0, "summary": m,
            "rows": np.asarray(r["row"]).tolist(), "success": np.asarray(r["success"], bool).tolist(),
            "move_cm": np.asarray(r["move_cm"]).tolist(),
            "goal_yaw_change_deg": np.asarray(r["goal_yaw_change_deg"]).tolist()}
        path.write_text(json.dumps(res, indent=1, default=float))
        log(f"[i21] {mode}: " + "  ".join(f"{s} {m[f'plan/{s}/success']:.1%} (n={m[f'plan/{s}/n']})"
                                         for s in ("all", "must_move", "turn_needed")))

    base = res["modes"].get("blind")
    if base is not None:
        masks = subset_masks(base["move_cm"], base["goal_yaw_change_deg"])
        for mode, v in res["modes"].items():
            if mode == "blind":
                continue
            if v["rows"] != base["rows"]:
                raise AssertionError(f"{mode} planned other start rows than blind")
            s, b = np.asarray(v["success"]), np.asarray(base["success"])
            v["vs_blind"] = {name: paired(s[mk], b[mk]) for name, mk in masks.items()}
            p = v["vs_blind"]["all"]
            log(f"[i21] {mode} vs blind: won {p['won']}, lost {p['lost']}, sign test p = {p['sign_p']:.3g}")
        path.write_text(json.dumps(res, indent=1, default=float))
    log(f"[i21] wrote {path}")


if __name__ == "__main__":
    main()
