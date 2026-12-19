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
     zero      an all-zero plan executed with no search (do-nothing control; not in the default list)
3. Write <out>/proposal_eval.json: success all / must_move / turn_needed per mode (plus the rotation-aware
   success_pose15 and turn_needed's median final yaw error), paired won/lost vs blind with an exact sign test,
   and the head's held-out regression error vs a predict-the-mean baseline. With both init and only: a
   'corruption' block (episodes the head alone solved but CEM starting from it lost, with the model's cost of
   both plans). Resumable: modes already in the json are skipped.

--frame-cache DIR: read the head's training frames from a frame cache (frame_cache.FrameCache, rows from
scripts/diag/frame_cache_rows.py) instead of decoding the h5 (~75 min per arm).
--random-init SEED: control. The encoder + projector (what makes the note) are re-initialised as an untrained
model's (proposal.randomize_encoder), the head is trained on those notes, and the planner plans with the same
random encoder (weights exported to <out>/_weights_random). Only the head-only modes (only, zero) are allowed:
CEM with a random-encoder model would be meaningless. Use its own --out (refused if it holds a trained-encoder
head or json).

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

MODES = ("blind", "init", "only", "shuffled", "shuffled_goal", "zero")
DEFAULT_MODES = ("blind", "init", "only", "shuffled", "shuffled_goal")
RANDOM_INIT_MODES = ("only", "zero")  # head-only: the planner's model is never asked to score a plan


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training run folder (config.yaml + checkpoints/)")
    ap.add_argument("--h5", required=True, help="the recording, e.g. /scratch/cube_single_expert.h5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", help="checkpoint (default: latest finished epoch, else resume.pt)")
    ap.add_argument("--head", help="an existing proposal_head.pt (default: <out>/proposal_head.pt, trained if missing)")
    ap.add_argument("--modes", default=None, help=f"default {','.join(DEFAULT_MODES)} "
                    f"({','.join(RANDOM_INIT_MODES)} with --random-init); also: zero")
    ap.add_argument("--num-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42, help="start-row draw and CEM seed")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--cache-dir", help="planner cache: folder with datasets/<name>.h5 (default: made from --h5)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--frame-cache", help="frame cache dir (rows.npy, frames.u8, DONE) holding the head's training "
                    "frames; default: decode them from the h5")
    ap.add_argument("--random-init", type=int, default=None, metavar="SEED",
                    help="control: re-initialise the encoder + projector under this seed (modes only,zero)")
    # head training
    ap.add_argument("--stride", type=int, default=5, help="encode every Nth row (5 = one model step)")
    ap.add_argument("--max-pairs", type=int, default=200_000, help="cap on training pairs (0 = all)")
    ap.add_argument("--val-pairs", type=int, default=20_000, help="cap on held-out pairs for the regression error")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--head-seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.modes is None:
        a.modes = ",".join(RANDOM_INIT_MODES if a.random_init is not None else DEFAULT_MODES)
    bad = [m for m in a.modes.split(",") if m not in MODES]
    if bad:
        ap.error(f"unknown modes {bad}; choose from {MODES}")
    if a.random_init is not None:
        bad = [m for m in a.modes.split(",") if m not in RANDOM_INIT_MODES]
        if bad:
            ap.error(f"--random-init allows only {RANDOM_INIT_MODES}: {bad} would plan with a random-encoder "
                     "world model, which means nothing")
    return a


def headline(m: dict) -> dict:
    """The per-mode numbers read first, from summarize's output (NaN when the pose was unreadable)."""
    nan = float("nan")
    out = {f"success_pose15_{s}": m.get(f"plan/{s}/success_pose15", nan) for s in ("all", "must_move", "turn_needed")}
    out["yaw_err_end_median_turn_needed"] = m.get("plan/turn_needed/yaw_err_end_median", nan)
    return out


def main(argv=None):
    a = parse(argv)
    import torch

    from jepa_research import evaluation as ev
    from jepa_research.cube_planning import (planner_cache_dir, run_planning, subset_masks, summarize,
                                             write_episodes_csv)
    from jepa_research.distractor import Distractor
    from jepa_research.fovea import Fovea
    from jepa_research.proposal import (AUDIT_COLS, corruption_report, load_proposal, paired, randomize_encoder,
                                        run_val_episodes, train_proposal)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(a.run)
    h5 = Path(a.h5).expanduser()
    path = out / "proposal_eval.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if res and res.get("random_init") != a.random_init:  # trained-encoder and random-encoder results never mix
        sys.exit(f"proposal_eval: {path} was written with random_init={res.get('random_init')}, this call has "
                 f"{a.random_init}; use another --out")
    t0 = time.time()
    cfg, val_eps = run_val_episodes(run, a.h5)
    if Distractor.from_cfg(cfg) is not None or Fovea.from_cfg(cfg) is not None:
        sys.exit("proposal_eval: distractor / fovea runs are not supported (the head reads clean, full frames)")
    log(f"[i21] {len(val_eps)} validation episodes ({time.time() - t0:.0f}s to index)")

    source = a.ckpt or str(ev.pick_checkpoint(run))
    head_path = Path(a.head) if a.head else out / "proposal_head.pt"
    model, info = ev.load_model(source, device)
    if a.random_init is not None:
        if not (Path(source).suffix == ".pt" and (Path(source).parent / "config.json").exists()):
            sys.exit("proposal_eval: --random-init needs a .pt checkpoint with config.json next to it")
        n = len(randomize_encoder(model, a.random_init))
        log(f"[i21] CONTROL: encoder + projector re-initialised ({n} tensors, seed {a.random_init})")
    if not head_path.exists():
        t0 = time.time()
        _, meta = train_proposal(model, h5, val_eps, head_path.parent, run_name=cfg.get("run_name") or run.name,
                                 checkpoint=source, img_size=int(cfg.img_size), stride=a.stride,
                                 max_pairs=a.max_pairs or None, val_pairs=a.val_pairs or None, hidden=a.hidden,
                                 depth=a.depth, epochs=a.epochs, seed=a.head_seed, device=device,
                                 frame_cache=a.frame_cache, random_init=a.random_init, log=log)
        log(f"[i21] head trained in {time.time() - t0:.0f}s")
    meta = load_proposal(head_path).meta
    if meta.get("random_init") != a.random_init:
        sys.exit(f"proposal_eval: {head_path} was trained with random_init={meta.get('random_init')}, this call "
                 f"has {a.random_init}; use another --out (or --head)")
    if not np.array_equal(np.asarray(meta["excluded_episodes"]), np.asarray(val_eps)):
        sys.exit("proposal_eval: the head's held-out episodes are not this run's validation episodes")
    reg = meta["regression"]["heldout"]
    log(f"[i21] head on held-out episodes: mse {reg['mse']:.3f} vs predict-the-mean {reg['mse_mean_baseline']:.3f} "
        f"(zeros {reg['mse_zero_baseline']:.3f}), r2 {reg['r2_vs_mean']:.3f}")

    if a.random_init is not None:  # the planner computes the notes with its own model: give it the random encoder
        policy = str(ev.export_weights(model, json.loads((Path(source).parent / "config.json").read_text()),
                                       out / "_weights_random"))
    elif info.get("partial"):  # the planner needs LeWM's weights format
        policy = str(ev.export_weights(model, json.loads((Path(source).parent / "config.json").read_text()),
                                       out / "_weights"))
    else:
        policy = str(Path(source).resolve())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res.update({"run": str(run), "checkpoint": source, "head": str(head_path), "num_eval": a.num_eval,
                "random_init": a.random_init,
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
        if all(c in r for c in AUDIT_COLS):  # mode init: the model's cost of the head's vs CEM's plan
            res["modes"][mode]["audit"] = {c: np.asarray(r[c], float).tolist() for c in AUDIT_COLS}
        path.write_text(json.dumps(res, indent=1, default=float))
        log(f"[i21] {mode}: " + "  ".join(f"{s} {m[f'plan/{s}/success']:.1%} (n={m[f'plan/{s}/n']})"
                                         for s in ("all", "must_move", "turn_needed")))

    for v in res["modes"].values():  # also for modes resumed from an older json
        v.update(headline(v.get("summary", {})))
    if "init" in res["modes"] and "only" in res["modes"]:
        res["corruption"] = c = corruption_report(res["modes"]["init"], res["modes"]["only"])
        log(f"[i21] init vs only: lost {c['init_lost_vs_only']} (CEM's plan cheaper for the model in "
            f"{c['lost_cem_cheaper']}), won {c['init_won_vs_only']}")
    path.write_text(json.dumps(res, indent=1, default=float))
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
