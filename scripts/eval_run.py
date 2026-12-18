"""Score one training run (or a published model) the same way for every arm.

Writes results/phase3/eval/<run>/metrics.json, plus probes.csv, drift.csv and
planning_episodes.csv. Each part can be skipped. See src/jepa_research/evaluation.py
for what is measured and why.

Our run (latest finished epoch, else resume.pt):
    python scripts/eval_run.py --run /scratch/outputs/cube-sigreg-none-s0
I20, the same checkpoint planned again with an action prior (cost / sample / corr), next to the
clean plan/* (--action-prior-only keeps the clean planning results already in metrics.json):
    python scripts/eval_run.py --run /scratch/outputs/cube-sigreg-idm-s0 --skip-probes --skip-drift \
        --action-prior cost --action-prior-only
Published model, Phase 1 episodes (to check the pipeline reproduces Phase 1):
    python scripts/eval_run.py --hf quentinll/lewm-cube --config configs/cube.yaml \
        --h5 /scratch/cube_single_expert.h5 --probe-from phase1
"""
from __future__ import annotations

import argparse
import csv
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
from jepa_research.distractor import Distractor  # noqa: E402
from jepa_research.fovea import Fovea  # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="a training run folder (config.yaml + checkpoints/)")
    src.add_argument("--hf", help="a published model, e.g. quentinll/lewm-cube (needs --config)")
    ap.add_argument("--ckpt", help="a specific checkpoint file (default: latest epoch, else resume.pt)")
    ap.add_argument("--config", help="data config for --hf, e.g. configs/cube.yaml")
    ap.add_argument("--name", help="output folder name (default: the run name)")
    ap.add_argument("--h5", help="recording to read (default: the run's data.dataset.name)")
    ap.add_argument("--out", default="results/phase3/eval")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=None, help="loader workers for drift (default: the run's)")
    ap.add_argument("--skip-probes", action="store_true")
    ap.add_argument("--skip-drift", action="store_true")
    ap.add_argument("--skip-planning", action="store_true")
    ap.add_argument("--no-audit", action="store_true", help="skip PlanAudit (expert vs CEM cost, executed-plan dream gap)")
    ap.add_argument("--probe-episodes", type=int, default=250)
    ap.add_argument("--probe-stride", type=int, default=5, help="every Nth frame (5 = one model step)")
    ap.add_argument("--probe-from", choices=["val", "phase1"], default="val",
                    help="val: the trainer's held-out episodes; phase1: the episodes Phase 1 used")
    ap.add_argument("--probe-readers", default="linear,knn,trees",
                    help="'none' = only note health and redundancy (keeps earlier probe results)")
    ap.add_argument("--drift-clips", type=int, default=1024)
    ap.add_argument("--drift-k", type=int, default=10)
    ap.add_argument("--drift-batch", type=int, default=32)
    ap.add_argument("--plan-episodes", type=int, default=200)
    ap.add_argument("--plan-seed", type=int, default=42)
    ap.add_argument("--plan-batch", type=int, default=25)
    ap.add_argument("--plan-fovea-goal-current", action="store_true",
                    help="fovea runs (I07): also plan with the goal crop centred on the CURRENT hand instead of "
                         "the goal row's recorded hand (the fairness control); metrics under plan/fovea_goal_current/")
    ap.add_argument("--action-prior", choices=["cost", "sample", "corr"],
                    help="I20: also plan with CEM kept near the recorded actions (src/jepa_research/prior_cem.py): "
                         "cost = + weight * Mahalanobis^2 penalty; sample = start from the data's mean/std and clip; "
                         "corr = sample with the data's correlations. Results under plan/actionprior/<tag>/")
    ap.add_argument("--action-prior-weight", type=float, default=None, help="cost mode only (default 1.0)")
    ap.add_argument("--action-prior-clip", type=float, default=None,
                    help="sample/corr only: clip samples to mean +/- this many std (default 3; 0 = off)")
    ap.add_argument("--action-prior-tag", help="name of the results (default: the mode), e.g. cost-w0.3")
    ap.add_argument("--action-prior-only", action="store_true",
                    help="with --action-prior: skip the clean planning (keeps plan/* from an earlier call)")
    ap.add_argument("--cache-dir", help="planner cache: folder with datasets/<name>.h5 (default: made from --h5)")
    return ap.parse_args()


def load_cfg(args):
    if args.run:
        cfg = OmegaConf.load(Path(args.run) / "config.yaml")
    else:
        if not args.config:
            sys.exit("--hf needs --config (e.g. configs/cube.yaml) for the data settings")
        from jepa_research.train import load_config

        cfg = load_config([args.config])
    if args.h5:
        cfg.data.dataset.name = args.h5
    if cfg.get("surprise"):
        cfg.surprise.enabled = False  # weights only matter for training
    if args.workers is not None:
        cfg.loader.num_workers = args.workers
    return cfg


def action_prior_spec(args):
    """The PriorSpec and results tag for --action-prior, or (None, None); exits on nonsense combinations."""
    import re

    if not args.action_prior:
        bad = [f for f, on in (("--action-prior-only", args.action_prior_only),
                               ("--action-prior-weight", args.action_prior_weight is not None),
                               ("--action-prior-clip", args.action_prior_clip is not None),
                               ("--action-prior-tag", args.action_prior_tag is not None)) if on]
        if bad:
            sys.exit(f"{', '.join(bad)} need --action-prior")
        return None, None
    if args.skip_planning:
        sys.exit("--action-prior plans with an action prior: it cannot be combined with --skip-planning")
    from jepa_research.prior_cem import PriorSpec

    try:
        spec = PriorSpec.from_args(args.action_prior, args.action_prior_weight, args.action_prior_clip)
    except ValueError as e:
        sys.exit(f"--action-prior {args.action_prior}: {e}")
    tag = args.action_prior_tag or spec.tag()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", tag):
        sys.exit(f"--action-prior-tag {tag!r}: use lower-case letters, digits, '.', '_' or '-'")
    return spec, tag


def main():
    args = parse()
    prior_spec, prior_tag = action_prior_spec(args)
    cfg = load_cfg(args)
    name = args.name or (Path(args.run).name if args.run else args.hf.replace("/", "--"))
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    source = args.ckpt or (str(ev.pick_checkpoint(Path(args.run))) if args.run else args.hf)
    model, info = ev.load_model(source, device)
    # a published model is its own arm (the --config's default run_name says nothing about it)
    arm, seed = ev.arm_and_seed(cfg.get("run_name") or name) if args.run else (f"published {args.hf}", None)
    result = {"name": name, "arm": arm, "seed": seed, **info, "metrics": {}, "seconds": {}}
    old = out / "metrics.json"
    if old.exists():  # parts run in separate calls (planning needs its own process's memory): merge
        prev = json.loads(old.read_text())
        if prev.get("checkpoint") == info["checkpoint"]:
            result = {**prev, **result, "metrics": prev.get("metrics", {}), "seconds": prev.get("seconds", {})}
    if info.get("partial"):
        print(f"[eval] NOTE: {source} is a mid-epoch checkpoint (epoch {info['epoch']}, step {info['step']})", flush=True)
    m = result["metrics"]

    from jepa_research.data import load_dataset

    h5 = Path(str(cfg.data.dataset.name)).expanduser()
    need_data = not (args.skip_probes and args.skip_drift)
    if need_data:
        t0 = time.time()
        base = load_dataset(cfg)  # the trainer's clips: defines the held-out episodes
        val_eps = ev.val_episodes(base, cfg)
        print(f"[eval] {len(val_eps)} held-out episodes ({time.time() - t0:.0f}s to index)", flush=True)

        if args.probe_from == "val":
            rng = np.random.default_rng(cfg.data_seed + 3)
            eps = np.sort(rng.choice(val_eps, size=min(args.probe_episodes, len(val_eps)), replace=False))
        else:  # exactly scripts/cube_rotation_check.py: encode_episodes(n_episodes=250, seed=1)
            import h5py

            with h5py.File(h5, "r") as f:
                n_eps = len(f["ep_len"])
            eps = np.sort(np.random.default_rng(1).choice(n_eps, size=min(args.probe_episodes, n_eps), replace=False))
    d = None  # notes of the probe episodes: for the probes, and to fit the drift reader
    distractor = Distractor.from_cfg(cfg)  # the run's own distractor (data.distractor), painted on its frames
    fovea = Fovea.from_cfg(cfg)  # I07: the run's fovea (data.fovea); its model needs every frame's crop centre

    if not args.skip_probes:
        t0 = time.time()
        d = ev.encode_frames_h5(model, h5, eps, args.probe_stride, cfg.img_size, device, distractor=distractor,
                                fovea=fovea)
        m.update(ev.note_health(d["z"]))
        if fovea is not None:
            m.update(ev.fovea_coverage(fovea, d))
            print(f"[eval] fovea: cube centre inside the crop in {m['fovea/cube_in_crop_frac']:.1%} of probe frames", flush=True)
        targets = ev.probe_targets(d["observation"], d["privileged_block_0_pos"], d["privileged_block_0_yaw"])
        if "distractor_xy" in d:  # I13 phase 2: how readable the distractor is (lower = dropped)
            targets.update({f"distractor_{c}": d["distractor_xy"][:, i] for i, c in enumerate("xy")})
            targets.update({f"distractor_{c}": d["distractor_rgb"][:, i] for i, c in enumerate("rgb")})
        readers = () if args.probe_readers == "none" else tuple(args.probe_readers.split(","))
        m.update(ev.run_probes(d["z"], targets, d["episode"], readers))
        m.update(ev.note_redundancy(d["z"], d["episode"], d["privileged_block_0_pos"], d["privileged_block_0_yaw"]))
        blocks = ev.stream_blocks(OmegaConf.to_container(cfg.streams, resolve=True) if "streams" in cfg else None,
                                  d["z"].shape[1])
        gate_rng = OmegaConf.select(cfg, "predictor.contact_gate.body_range")
        if OmegaConf.select(cfg, "predictor.contact_gate.enabled") and gate_rng is not None and "body" not in blocks:
            blocks.update(ev.stream_blocks({"body": list(gate_rng)}, d["z"].shape[1]))  # I17: gate-only body range
        if blocks and readers:
            m.update(ev.block_probes(d["z"], targets, d["episode"], blocks, readers))
            for part in ("whole", *[p for b in blocks for p in (b, f"{b}_rest")]):
                pb = f"probe_block/{part}/"
                print(f"[eval] block {part} ({m[pb + 'dims']} dims): cube yaw {m.get(pb + 'cube_yaw_mean/linear', float('nan')):.3f} "
                      f"linear / {m.get(pb + 'cube_yaw_mean/trees', float('nan')):.3f} trees, cube position "
                      f"{m.get(pb + 'cube_pos_mean/linear', float('nan')):.3f} linear", flush=True)
        result["probe_frames"] = int(len(d["z"]))
        result["probe_episodes"] = [int(e) for e in eps]
        result["seconds"]["probes"] = time.time() - t0
        with open(out / "probes.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            w.writerows(sorted((k, v) for k, v in m.items() if k.startswith(("probe/", "probe_block/", "health/"))))
        rd = "health/redundancy/"
        print(f"[eval] redundancy: slots R2>0.9 from the rest {m[rd + 'slots_r2_gt_0.9']}, "
              f"pairs |corr|>0.9 {m[rd + 'pairs_corr_gt_0.9']}, PCs 90/99% {m[rd + 'pcs_90']}/{m[rd + 'pcs_99']}, "
              f"droppable for pos/yaw readers {m[rd + 'loo_pos_droppable']}/{m[rd + 'loo_yaw_droppable']}", flush=True)
        print(f"[eval] probes: rank {m['health/effective_rank']:.0f}, dead {m['health/dead_slots']}, "
              f"rotation mean (linear) {m.get('probe/rotation_mean/linear', float('nan')):.3f} "
              f"({result['seconds']['probes']:.0f}s)", flush=True)

    if not args.skip_drift:
        t0 = time.time()
        dcfg = cfg.copy()
        dcfg.num_preds = args.drift_k  # clips of history + k frames
        long = load_dataset(dcfg)
        idx = ev.drift_clip_indices(long, val_eps, args.drift_clips, cfg.data_seed + 2)
        kw = {"num_workers": cfg.loader.num_workers}
        if kw["num_workers"]:
            kw["persistent_workers"] = False
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(long, idx.tolist()),
                                             batch_size=args.drift_batch, shuffle=False, **kw)
        r = ev.measure_drift(model, loader, cfg.history_size, args.drift_k, cfg.img_size, device)
        for k in range(1, args.drift_k + 1):
            m[f"drift/k{k}/model"] = float(r["model"][k - 1])
            m[f"drift/k{k}/copy_last"] = float(r["copy_last"][k - 1])
        m["drift/note_spread"] = float(r["spread"])
        result["drift_clips"] = int(r["n_clips"])
        result["seconds"]["drift"] = time.time() - t0
        with open(out / "drift.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", "model", "copy_last"])
            w.writerows([(k, r["model"][k - 1], r["copy_last"][k - 1]) for k in range(1, args.drift_k + 1)])
        print("[eval] drift (0 = perfect, 1 = average-note guess): "
              + "  ".join(f"k={k} {r['model'][k - 1]:.3f} (copy {r['copy_last'][k - 1]:.3f})" for k in (1, 5, 10) if k <= args.drift_k)
              + f" ({result['seconds']['drift']:.0f}s)", flush=True)

        # the same drift in physical units (cm, degrees): a reader fitted on the probe
        # episodes, scored on clips from the OTHER held-out episodes
        t0 = time.time()
        if d is None:
            d = ev.encode_frames_h5(model, h5, eps, args.probe_stride, cfg.img_size, device, distractor=distractor,
                                    fovea=fovea)
        read = ev.StateReader(d["z"], d["privileged_block_0_pos"], d["privileged_block_0_yaw"])
        state_eps = np.setdiff1d(val_eps, eps)
        if len(state_eps) == 0:
            sys.exit("no held-out episodes left outside the probe episodes for physical drift: lower --probe-episodes")
        sidx = ev.drift_clip_indices(long, state_eps, args.drift_clips, cfg.data_seed + 4)
        true_pos, _ = ev.clip_states(long, sidx, h5)
        sloader = torch.utils.data.DataLoader(torch.utils.data.Subset(long, sidx.tolist()),
                                              batch_size=args.drift_batch, shuffle=False, **kw)
        s = ev.measure_state_drift(model, sloader, read, true_pos, cfg.history_size, args.drift_k, cfg.img_size, device)
        for key, v in s.items():
            if key != "n_clips":
                for k in range(1, args.drift_k + 1):
                    unit, ref = key.split("/")
                    m[f"pdrift/k{k}/{unit}/{ref}"] = float(v[k - 1])
        result["state_drift_clips"] = int(s["n_clips"])
        result["state_drift_episodes"] = [int(e) for e in np.unique(np.asarray(long.clip_indices)[sidx, 0])]
        result["seconds"]["state_drift"] = time.time() - t0
        cols = [key for key in s if key != "n_clips"]
        with open(out / "drift_physical.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", *cols])
            w.writerows([(k, *(s[c][k - 1] for c in cols)) for k in range(1, args.drift_k + 1)])
        print("[eval] drift in cube position (cm, imagined vs real world): "
              + "  ".join(f"k={k} {s['pos_cm/model'][k - 1]:.2f} (copy {s['pos_cm/copy_last'][k - 1]:.2f}, "
                          f"reader floor {s['pos_cm/reader'][k - 1]:.2f})" for k in (1, 5, 10) if k <= args.drift_k)
              + f" ({result['seconds']['state_drift']:.0f}s)", flush=True)

    if not args.skip_planning:
        from jepa_research.cube_planning import (planner_cache_dir, read_episodes_csv, run_planning, summarize,
                                                 summarize_audit, summarize_contact, write_episodes_csv)

        if args.hf:
            policy = args.hf
        elif info.get("partial"):  # the planner needs LeWM's weights format
            ckpt_dir = Path(source).parent
            policy = str(ev.export_weights(model, json.loads((ckpt_dir / "config.json").read_text()), out / "_weights"))
        else:
            policy = str(Path(source).resolve())
        del model
        torch.cuda.empty_cache()
        clean = not (prior_spec is not None and args.action_prior_only)
        if clean:
            res = run_planning(policy, args.plan_episodes, args.plan_seed, args.plan_batch,
                               args.cache_dir or planner_cache_dir(h5), dataset_name=h5.stem,
                               log=lambda s: print(s, flush=True), fovea=fovea, audit=not args.no_audit)
            write_episodes_csv(res, out / "planning_episodes.csv")
            m.update(summarize(res["success"], res))
            m.update(summarize_contact(res["success"], res))
            m.update(summarize_audit(res))
            if "plan/audit/expert_rank" in m:
                print(f"[eval] audit: expert plan beats CEM's in {m['plan/audit/expert_rank']:.0%} of episodes; "
                      f"expert cost = {m['plan/audit/cost_expert_over_onestep']:.1f}x one-step error; CEM plan's "
                      f"dream-vs-reality gap after 1 block {m['plan/audit/gap_k1_over_onestep_success']:.1f}x "
                      f"(successes) vs {m['plan/audit/gap_k1_over_onestep_failure']:.1f}x (failures)", flush=True)
            result["seconds"]["planning"] = res["seconds"]
            print("[eval] planning: " + "  ".join(f"{s} {m[f'plan/{s}/success']:.1%} (n={m[f'plan/{s}/n']})"
                                                  for s in ("all", "must_move", "turn_needed")), flush=True)
        elif (out / "planning_episodes.csv").exists():  # the clean run's contact split, from its episodes
            prev = read_episodes_csv(out / "planning_episodes.csv")
            m.update(summarize_contact(prev["success"], prev))
        if prior_spec is not None:
            if "plan/all/success" not in m:
                print("[eval] WARNING: no clean planning in metrics.json for this checkpoint; plan/actionprior/* "
                      "has nothing to compare with (drop --action-prior-only)", flush=True)
            # I20: the same checkpoint and episodes, CEM kept near the recorded actions
            res = run_planning(policy, args.plan_episodes, args.plan_seed, args.plan_batch,
                               args.cache_dir or planner_cache_dir(h5), dataset_name=h5.stem,
                               log=lambda s: print(s, flush=True), fovea=fovea, audit=not args.no_audit,
                               action_prior=prior_spec)
            write_episodes_csv(res, out / f"planning_episodes_actionprior_{prior_tag}.csv")
            p = f"plan/actionprior/{prior_tag}/"
            part = {**summarize(res["success"], res), **summarize_contact(res["success"], res), **summarize_audit(res)}
            m.update({p + k[len("plan/"):]: v for k, v in part.items()})
            result["seconds"][f"planning_actionprior_{prior_tag}"] = res["seconds"]
            result.setdefault("actionprior", {})[prior_tag] = prior_spec.as_dict()
            print(f"[eval] planning with action prior {prior_tag}: " + "  ".join(
                f"{s} {m[f'{p}{s}/success']:.1%} (clean {m.get(f'plan/{s}/success', float('nan')):.1%})"
                for s in ("all", "must_move", "must_move_nocontact")), flush=True)
            if f"{p}audit/gap_k1_over_onestep_failure" in m:
                print(f"[eval] action prior {prior_tag} audit: CEM blocks' Mahalanobis {m.get(p + 'audit/ood_cem_failure', float('nan')):.1f} "
                      f"(failures; clean {m.get('plan/audit/ood_cem_failure', float('nan')):.1f}); dream-vs-reality gap after 1 "
                      f"block on failures {m[p + 'audit/gap_k1_over_onestep_failure']:.1f}x "
                      f"(clean {m.get('plan/audit/gap_k1_over_onestep_failure', float('nan')):.1f}x)", flush=True)
        if distractor is not None and clean:
            # the same checkpoint and episodes with the run's square painted on the planner's
            # observation (following the episode as in training) and an independent one on the goal
            res = run_planning(policy, args.plan_episodes, args.plan_seed, args.plan_batch,
                               args.cache_dir or planner_cache_dir(h5), dataset_name=h5.stem,
                               log=lambda s: print(s, flush=True), distractor=distractor, fovea=fovea)
            write_episodes_csv(res, out / "planning_episodes_distractor.csv")
            m.update({"plan/distractor/" + k[len("plan/"):]: v for k, v in summarize(res["success"], res).items()})
            result["seconds"]["planning_distractor"] = res["seconds"]
            print("[eval] planning with the distractor: " + "  ".join(
                f"{s} {m[f'plan/distractor/{s}/success']:.1%} (clean {m[f'plan/{s}/success']:.1%})"
                for s in ("all", "must_move", "turn_needed")), flush=True)

        if fovea is not None and args.plan_fovea_goal_current and clean:
            import copy

            ctl = copy.copy(fovea)
            ctl.goal_center = "current"
            res = run_planning(policy, args.plan_episodes, args.plan_seed, args.plan_batch,
                               args.cache_dir or planner_cache_dir(h5), dataset_name=h5.stem,
                               log=lambda s: print(s, flush=True), fovea=ctl)
            write_episodes_csv(res, out / "planning_episodes_fovea_goal_current.csv")
            m.update({"plan/fovea_goal_current/" + k[len("plan/"):]: v for k, v in summarize(res["success"], res).items()})
            result["seconds"]["planning_fovea_goal_current"] = res["seconds"]
            print("[eval] planning, goal crop at the current hand: " + "  ".join(
                f"{s} {m[f'plan/fovea_goal_current/{s}/success']:.1%} (recorded hand {m[f'plan/{s}/success']:.1%})"
                for s in ("all", "must_move", "turn_needed")), flush=True)

    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float))
    print(f"[eval] wrote {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
