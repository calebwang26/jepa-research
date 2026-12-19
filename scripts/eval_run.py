"""Score one training run (or a published model) the same way for every arm.

Writes results/phase3/eval/<run>/metrics.json, plus probes.csv, drift.csv and
planning_episodes.csv. Each part can be skipped. See src/jepa_research/evaluation.py
for what is measured and why.

Our run (latest finished epoch, else resume.pt):
    python scripts/eval_run.py --run /scratch/outputs/cube-sigreg-none-s0
I16, the same checkpoint planned a second time with a precision-weighted goal cost
(fit it first with scripts/precision_fit.py; --precision-only skips the clean planning
when its results are already in metrics.json, on the same episodes, seeding and batch):
    python scripts/eval_run.py --run /scratch/outputs/cube-sigreg-idm-s0 --skip-probes --skip-drift \
        --precision static --precision-only
Published model, Phase 1 episodes (to check the pipeline reproduces Phase 1):
    python scripts/eval_run.py --hf quentinll/lewm-cube --config configs/cube.yaml \
        --h5 /scratch/cube_single_expert.h5 --probe-from phase1
Same run with I14 snap-back (a clean-up inside every imagined step; fit it first with
scripts/snapback_fit.py). Written to its own folder, <run>-snap<kind><alpha%> (e.g.
cube-sigreg-idm-s2-snapknn30), so summary.md shows it next to the plain run. It refuses to score
when the fit's .json is missing, when the fit saw an episode scored here, and when the folder or
the plain eval it is compared with was made with other settings:
    python scripts/eval_run.py --run /scratch/outputs/cube-sigreg-idm-s2 --snapback knn --probe-readers none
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
from jepa_research.precision import PRECISION_PROTOCOL  # noqa: E402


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
    ap.add_argument("--plan-seeding", choices=["batch", "episode"], default="episode",
                    help="batch = LeWM's CEM seeding (depends on batch composition); episode = per episode and step")
    ap.add_argument("--cem-seed", type=int, default=None, help="with --plan-seeding episode: another replay of the same episodes")
    ap.add_argument("--no-audit", action="store_true", help="skip PlanAudit (expert vs CEM cost, executed-plan dream gap)")
    ap.add_argument("--extra-block", action="append", default=[], metavar="NAME:LO:HI",
                    help="extra note block for block readers, half-open dims [LO, HI) (repeatable); e.g. a same-size "
                         "control block on a run without streams")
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
    ap.add_argument("--cem-samples", type=int, default=None,
                    help="CEM samples per iteration (default: LeWM's 300); topk scales to keep the 10%% elite fraction")
    ap.add_argument("--cem-iters", type=int, default=None, help="CEM iterations (default: LeWM's 30)")
    ap.add_argument("--plan-extra", type=int, default=0,
                    help="plan this many more episodes after the usual --plan-episodes (first ones unchanged); "
                         "plan/* then covers all, plan/first<N>/* the usual N")
    ap.add_argument("--plan-batch", type=int, default=25)
    ap.add_argument("--precision", help="I16: also plan with a precision-weighted cost: a .pt from "
                    "scripts/precision_fit.py, or its name in <run>/precision/ (e.g. static, head, static-pca)")
    ap.add_argument("--precision-mode", choices=["weighted", "nll"], default="weighted")
    ap.add_argument("--precision-penalty", type=float, default=0.0, help="nll mode with an input=pred head only")
    ap.add_argument("--precision-only", action="store_true",
                    help="with --precision: skip the clean planning (keeps plan/* from an earlier call)")
    ap.add_argument("--plan-fovea-goal-current", action="store_true",
                    help="fovea runs (I07): also plan with the goal crop centred on the CURRENT hand instead of "
                         "the goal row's recorded hand (the fairness control); metrics under plan/fovea_goal_current/")
    ap.add_argument("--cache-dir", help="planner cache: folder with datasets/<name>.h5 (default: made from --h5)")
    sn = ap.add_argument_group("I14 snap-back (off unless --snapback is given)")
    sn.add_argument("--snapback", help="knn | dae | resid (= <run>/snapback/<kind>.pt) or a .pt path")
    sn.add_argument("--snap-alpha", type=float, help="strength (default: the one it was fitted with)")
    sn.add_argument("--snap-k", type=int, help="nearest neighbours for knn (default: as fitted)")
    sn.add_argument("--snap-every", type=int, help="clean up every Nth imagined step only (default 1)")
    sn.add_argument("--snap-ref-every", type=int,
                    help="planning: every Nth CEM cost call, also roll the candidates out without snap-back "
                         "(candidate spread, elite overlap); 0 = off (default 10)")
    args = ap.parse_args()
    snap_opts = ("snap_alpha", "snap_k", "snap_every", "snap_ref_every")
    if not args.snapback:
        given = [o for o in snap_opts if getattr(args, o) is not None]
        if given:
            ap.error(f"{', '.join('--' + o.replace('_', '-') for o in given)} need --snapback")
    else:
        if args.hf and not args.snapback.endswith(".pt"):
            ap.error("--hf with --snapback needs the clean-up's .pt path (there is no run folder to find it in)")
        if args.precision:
            ap.error("--snapback with --precision changes two things in the planner at once, and the precision was "
                     "fitted on imagination without snap-back: score them separately")
        if args.skip_drift and args.skip_planning:
            ap.error("--snapback changes only imagined steps (drift and planning); both are skipped, nothing to measure")
        args.snap_every = 1 if args.snap_every is None else args.snap_every
        args.snap_ref_every = 10 if args.snap_ref_every is None else args.snap_ref_every
        if args.snap_every < 1 or args.snap_ref_every < 0:
            ap.error("--snap-every must be >= 1 and --snap-ref-every >= 0")
        if args.snap_alpha is not None and args.snap_alpha < 0:
            ap.error("--snap-alpha must be >= 0")
        if args.snap_k is not None and args.snap_k < 1:
            ap.error("--snap-k must be >= 1")
    return args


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


def drift_settings(args, cfg) -> dict:
    """What decides which clips the drift part scores, kept in metrics.json (as planning_settings for
    planning) so that two evals, or two calls into one folder, can be checked for comparing like with like."""
    return {"k": args.drift_k, "clips": args.drift_clips, "data_seed": int(cfg.data_seed),
            "probe_episodes": args.probe_episodes, "probe_from": args.probe_from, "probe_stride": args.probe_stride}


def plain_folder(args, out: Path) -> Path:
    """Where the same run's eval without snap-back lives: <run>-snapknn30 -> <run>."""
    if args.name and "-snap" in args.name:
        return out.parent / args.name.rsplit("-snap", 1)[0]
    return out.parent / (Path(args.run).name if args.run else args.hf.replace("/", "--"))


def check_plain(args, out: Path, result: dict, rows: list | None = None) -> dict | None:
    """The plain eval this snap-back eval is judged against, or None if it was not made yet. Refuses
    (exit code 1, nothing written) if the two do not score the same thing: a delta between different
    checkpoints, clips or episodes is not an effect of snap-back. rows: the starts the planner is about
    to take (default: those it took, from the folder's planning_episodes.csv)."""
    from jepa_research import snapback as sb

    plain = plain_folder(args, out)
    if not (plain / "metrics.json").exists():
        return None
    p = json.loads((plain / "metrics.json").read_text())
    if rows is None and "plan/all/success" in result["metrics"]:
        rows = sb.planning_rows(out)
    bad = sb.comparison_problems(p, result, sb.planning_rows(plain), rows)
    if bad:
        sys.exit(f"this eval cannot be compared with the plain eval in {plain}: {'; '.join(bad)}. Score both with "
                 "the same settings, or write this one to another --out")
    return p


def resolve_precision(args):
    """--precision as a file, or a name in <run>/precision/ (static -> static.pt). None if unset."""
    if not args.precision:
        return None
    p = Path(args.precision)
    if not p.exists() and args.run:
        p = Path(args.run) / "precision" / (args.precision if args.precision.endswith(".pt") else f"{args.precision}.pt")
    if not p.exists():
        sys.exit(f"--precision {args.precision}: no such file (fit it with scripts/precision_fit.py)")
    return p.resolve()


def check_precision_file(precision: Path, h5: Path, ckpt, plan_episodes: int, plan_seed: int,
                         plan_extra: int = 0) -> None:
    """Exit unless the precision file was fitted on THIS checkpoint (same weights file), its episode
    ids come from THIS recording (--h5), its fit episodes are listed, non-empty and match the hash
    recorded at fit time, and none of them is an episode this eval's planning scores."""
    from jepa_research.cube_planning import planning_episodes
    from jepa_research.precision import (Precision, check_provenance, checkpoint_identity, episode_hash,
                                         recording_identity)

    prov = Precision.load(precision).provenance  # the .pt's copy is the one trusted
    js = precision.with_suffix(".json")
    if prov and js.exists():  # the human-readable report must describe the same fit
        listed = json.loads(js.read_text()).get("train_episodes")
        if listed is None or episode_hash(listed) != prov.get("train_episodes_sha256"):
            sys.exit(f"{js.name} and {precision.name} disagree on the fit episodes: refit it")
    scored = planning_episodes(h5, plan_episodes, plan_seed, extra=plan_extra)
    try:
        check_provenance(prov, scored, checkpoint_identity(ckpt), recording_identity(h5),
                         f"planning ({plan_episodes} + {plan_extra} starts, seed {plan_seed})")
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"[eval] precision {precision.name}: fitted on this checkpoint ({Path(ckpt).name}) and recording, on none "
          f"of the {len(scored)} planning episodes", flush=True)


PLAN_MATCH = ("num_eval", "extra", "solver", "seed", "seeding", "cem_seed", "batch", "start_episodes_sha256", "checkpoint_sha256",
              "recording_sha256", "recording_size")


def planning_settings(args, h5: Path, ckpt, solver: dict | None = None) -> dict:
    """What a planning pass is scored on: episodes (count, seed, a hash of the start episodes), CEM
    seeding, batch (LeWM's batch seeding makes results depend on it), checkpoint and recording."""
    from jepa_research.cube_planning import planning_episodes
    from jepa_research.precision import episode_hash, file_sha256, recording_identity

    s = {"num_eval": args.plan_episodes, "extra": args.plan_extra, "solver": dict(solver or {}), "seed": args.plan_seed, "seeding": args.plan_seeding,
         "cem_seed": args.cem_seed, "batch": args.plan_batch, "checkpoint": str(ckpt),
         "checkpoint_sha256": file_sha256(ckpt) if ckpt and Path(str(ckpt)).is_file() else None}
    try:
        rec = recording_identity(h5)
        s.update(recording=rec["path"], recording_size=rec["size"], recording_sha256=rec["index_sha256"])
        s["start_episodes_sha256"] = episode_hash(planning_episodes(h5, args.plan_episodes, args.plan_seed, extra=args.plan_extra))
    except Exception as e:  # noqa: BLE001  a plain eval must not fail on bookkeeping; --precision-only then refuses
        s["unavailable"] = f"{type(e).__name__}: {e}"
    return s


def check_plan_settings(stored: dict | None, current: dict) -> None:
    """--precision-only: exit unless the clean plan/* in metrics.json was scored on exactly the
    episodes, seeding, batch, checkpoint and recording this precision pass will use."""
    if not stored:
        sys.exit("--precision-only: metrics.json has no clean planning for this checkpoint, or none that records its "
                 "settings (episodes, seed, seeding, batch): drop --precision-only to plan both in this call")
    if "unavailable" in current or "unavailable" in stored:
        sys.exit(f"--precision-only: cannot confirm the clean planning's episodes "
                 f"({current.get('unavailable') or stored.get('unavailable')}): drop --precision-only")
    diff = [f"{k} {stored.get(k)!r} -> {current.get(k)!r}" for k in PLAN_MATCH if stored.get(k) != current.get(k)]
    if diff:
        sys.exit("--precision-only: the clean plan/* in metrics.json was scored on other settings than this call ("
                 + "; ".join(diff) + "): rerun with the same --plan-episodes/--plan-seed/--plan-seeding/--cem-seed/"
                 "--plan-batch/--h5, or drop --precision-only")


def precision_keys(plan: dict) -> dict:
    """plan/<x> -> plan/precision/<x> (the same summary, stored next to the clean one)."""
    return {"plan/precision/" + k[len("plan/"):]: v for k, v in plan.items()}


def check_precision_args(args):
    """Clear errors for combinations that make no sense."""
    if not args.precision:
        bad = [f for f, on in (("--precision-only", args.precision_only),
                               ("--precision-mode nll", args.precision_mode != "weighted"),
                               ("--precision-penalty", args.precision_penalty != 0.0)) if on]
        if bad:
            sys.exit(f"{', '.join(bad)} need --precision")
        return
    if args.skip_planning:
        sys.exit("--precision plans with a precision-weighted cost: it cannot be combined with --skip-planning")
    if args.hf:
        sys.exit("--precision is fitted on a run's own checkpoint (scripts/precision_fit.py --run): use --run, not --hf")
    if args.precision_penalty and args.precision_mode != "nll":
        sys.exit("--precision-penalty needs --precision-mode nll and a head fitted with --head-input pred")
    if args.precision_penalty < 0:
        sys.exit("--precision-penalty must be >= 0")


def main():
    args = parse()
    check_precision_args(args)
    solver = {}
    if args.cem_samples is not None:
        if args.cem_samples < 10:
            raise ValueError("--cem-samples must be at least 10 (topk = 10% of it)")
        solver.update(num_samples=args.cem_samples, topk=args.cem_samples // 10)
    if args.cem_iters is not None:
        if args.cem_iters < 1:
            raise ValueError("--cem-iters must be positive")
        solver["n_steps"] = args.cem_iters
    cfg = load_cfg(args)
    device = torch.device(args.device)
    snap = None
    if args.snapback:
        from jepa_research import snapback as sb

        snap_path = sb.resolve(args.snapback, args.run)
        if not snap_path.exists():
            sys.exit(f"no clean-up at {snap_path}: fit it first, e.g. python scripts/snapback_fit.py "
                     f"--run {args.run} --kind {args.snapback}")
        try:
            fitted = sb.read_fit_record(snap_path)
            sb.check_recording(fitted, sb.recording_identity(str(cfg.data.dataset.name)))
        except ValueError as e:  # a clear line on stderr, exit code 1
            sys.exit(str(e))
        snap = sb.load(snap_path, alpha=args.snap_alpha, k=args.snap_k, device=device)
        if snap.kind in ("knn", "dae") and snap.alpha > 1:
            sys.exit(f"--snap-alpha {snap.alpha} > 1: for {snap.kind} alpha blends the note with a real-looking one (0..1)")
    name = args.name or (Path(args.run).name if args.run else args.hf.replace("/", "--"))
    if snap is not None and not args.name:
        name = f"{name}-{sb.tag(snap, args.snap_every)}"
    out = Path(args.out) / name
    old = out / "metrics.json"
    prev = json.loads(old.read_text()) if old.exists() else None
    if snap is None and prev is not None and "snapback" in prev:
        sys.exit(f"{out} holds a snap-back eval: pick another --name or --out for an eval without it")
    if snap is not None and out == plain_folder(args, out):
        sys.exit(f"--name {name} is where the eval without snap-back belongs: pick another name")
    out.mkdir(parents=True, exist_ok=True)

    source = args.ckpt or (str(ev.pick_checkpoint(Path(args.run))) if args.run else args.hf)
    model, info = ev.load_model(source, device)
    # a published model is its own arm (the --config's default run_name says nothing about it)
    arm, seed = ev.arm_and_seed(cfg.get("run_name") or name) if args.run else (f"published {args.hf}", None)
    if snap is not None:  # derived from the run, not another seed of its arm: its own arm (as sleep/nap)
        arm, seed = name, None
    result = {"name": name, "arm": arm, "seed": seed, **info, "metrics": {}, "seconds": {}}
    h5 = Path(str(cfg.data.dataset.name)).expanduser()
    plan_settings = None
    if not args.skip_planning:
        plan_settings = planning_settings(args, h5, source if args.run else None, solver)
    hook = None
    if snap is not None:
        result["snapback"] = {"path": str(snap_path.resolve()), **snap.params(), "kind": snap.kind,
                              "every": args.snap_every, "fitted_on": fitted["checkpoint"], "protocol": sb.PROTOCOL,
                              "settings": {"kind": snap.kind, "alpha": snap.alpha, "k": snap.k, "metric": snap.metric,
                                           "every": args.snap_every, "fit_sha256": fitted["pt_sha256"]}}
        if fitted["checkpoint_sha256"] != sb.file_sha256(info["checkpoint"]):  # the weights, wherever the run was copied
            sys.exit(f"the clean-up was fitted on {fitted['checkpoint']} but this eval scores {info['checkpoint']}: "
                     "its notes come from another encoder/predictor. Refit it, or pass --ckpt to match.")
        fit_eps = set(int(e) for e in fitted["fit_episodes"])
        now = {} if args.skip_drift else {"drift_settings": drift_settings(args, cfg)}
        if not args.skip_planning:
            now.update(plan_settings=plan_settings,
                       plan_seeding={"seeding": args.plan_seeding, "cem_seed": args.cem_seed, "extra": args.plan_extra,
                                     "solver_overrides": solver})
        if prev is not None:
            try:
                sb.check_folder(prev, {**result, **now}, out)
            except ValueError as e:
                sys.exit(str(e))
        hook = sb.attach(model, snap, args.snap_every)  # predictor steps only: encoder, probes untouched
        print(f"[eval] snap-back {snap.kind}: alpha {snap.alpha}, k {snap.k}, every {args.snap_every} step(s), "
              f"bank {len(snap.bank)} notes -> {out}", flush=True)
    # parts run in separate calls (planning needs its own process's memory): merge
    if prev is not None and prev.get("checkpoint") == info["checkpoint"]:
        result = {**prev, **result, "metrics": prev.get("metrics", {}), "seconds": prev.get("seconds", {})}
    if snap is not None:
        result.update(now)  # what this call will score: compared with the plain eval before any of it runs
    elif not args.skip_drift:
        result["drift_settings"] = drift_settings(args, cfg)
    if info.get("partial"):
        print(f"[eval] NOTE: {source} is a mid-epoch checkpoint (epoch {info['epoch']}, step {info['step']})", flush=True)
    m = result["metrics"]

    from jepa_research.data import load_dataset

    precision = resolve_precision(args)
    if precision:  # before anything slow: refuse a precision fitted on another checkpoint/recording or scored episodes
        check_precision_file(precision, h5, source, args.plan_episodes, args.plan_seed, args.plan_extra)
        if args.precision_only:  # the clean plan/* it will be compared with must be on the same episodes
            check_plan_settings(result.get("plan_settings"), plan_settings)
    need_data = not (args.skip_probes and args.skip_drift) or snap is not None
    if need_data:
        t0 = time.time()
        base = load_dataset(cfg)  # the trainer's clips: defines the held-out episodes
        val_eps = ev.val_episodes(base, cfg)
        if snap is not None:  # no leakage: nothing the clean-up was fitted on is scored, here or in the planning call
            from jepa_research.cube_planning import planning_starts

            start_rows, start_eps = planning_starts(h5, args.plan_episodes, args.plan_seed, extra=args.plan_extra)
            leak = fit_eps & (set(int(e) for e in val_eps) | set(int(e) for e in start_eps))
            if leak:
                sys.exit(f"the clean-up was fitted on {len(leak)} episodes this eval scores (e.g. {sorted(leak)[:5]}): "
                         "refit it with the same --plan-episodes/--plan-seed/--plan-extra as this eval")
            print(f"[eval] snap-back fitted on {len(fit_eps)} episodes, none of them scored here", flush=True)
            # known before any model time is spent: the checkpoint, and which starts the planner would take
            check_plain(args, out, result, None if args.skip_planning else start_rows.tolist())
        if args.run:  # I23: a model that practised in the simulator is never probed on an episode it practised on
            from jepa_research.practice import refuse_practised

            refuse_practised(args.run, val_eps, "the probes and the drift")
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
        for spec in args.extra_block:
            parts = spec.split(":")
            if len(parts) != 3:
                raise ValueError(f"--extra-block {spec!r}: expected NAME:LO:HI")
            if parts[0] in blocks:
                raise ValueError(f"--extra-block {parts[0]!r}: the run already has a block of that name")
            blocks.update(ev.stream_blocks({parts[0]: [int(parts[1]), int(parts[2])]}, d["z"].shape[1]))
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
        if hook is not None:  # how far imagined notes sit from real ones, with and without the clean-up
            t0 = time.time()
            m.update(sb.drift_diagnostics(model, hook, snap, loader, cfg.history_size, args.drift_k, cfg.img_size, device))
            result["seconds"]["snap_diagnostics"] = time.time() - t0
            kk = args.drift_k
            print(f"[eval] snap-back k={kk}: distance to nearest real notes real {m[f'snapdiag/drift/k{kk}/bank_dist_real']:.3f}, "
                  f"plain imagination {m[f'snapdiag/drift/k{kk}/bank_dist_raw']:.3f}, snapped {m[f'snapdiag/drift/k{kk}/bank_dist_snap']:.3f}; "
                  f"spread real {m[f'snapdiag/drift/k{kk}/spread_real']:.3f} plain {m[f'snapdiag/drift/k{kk}/spread_raw']:.3f} "
                  f"snapped {m[f'snapdiag/drift/k{kk}/spread_snap']:.3f}", flush=True)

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

    if snap is not None and not args.skip_drift:
        check_plain(args, out, result)  # the drift clips, before the hours of planning
    if not args.skip_planning:
        from jepa_research.cube_planning import (planner_cache_dir, run_planning, subset_result, summarize, summarize_audit,
                                                 write_episodes_csv)

        if args.hf:
            policy = args.hf
        elif info.get("partial"):  # the planner needs LeWM's weights format
            ckpt_dir = Path(source).parent
            policy = str(ev.export_weights(model, json.loads((ckpt_dir / "config.json").read_text()), out / "_weights"))
        else:
            policy = str(Path(source).resolve())
        del model
        torch.cuda.empty_cache()
        stats, model_hook = [], None
        if snap is not None:
            def model_hook(wm):  # every imagined step of the planner through the same clean-up
                stats.append(sb.PlanStats(wm, sb.attach(wm, snap, args.snap_every), args.snap_ref_every,
                                         topk=solver.get("topk", 30)))
                return wm
        plan_kw = dict(num_eval=args.plan_episodes, seed=args.plan_seed, batch=args.plan_batch,
                       cache_dir=args.cache_dir or planner_cache_dir(h5), dataset_name=h5.stem,
                       log=lambda s: print(s, flush=True), fovea=fovea, seeding=args.plan_seeding,
                       cem_seed=args.cem_seed, solver_overrides=solver, extra_eval=args.plan_extra, model_hook=model_hook)
        if not (precision and args.precision_only):
            res = run_planning(policy, audit=not args.no_audit, **plan_kw)
            write_episodes_csv(res, out / "planning_episodes.csv")
            m.update(summarize(res["success"], res))
            m.update(summarize_audit(res))
            result["plan_seeding"] = {"seeding": args.plan_seeding, "cem_seed": args.cem_seed, "extra": args.plan_extra,
                                      "solver_overrides": solver}
            if args.plan_extra:
                first = subset_result(res, res["position"] < args.plan_episodes)
                pre = f"plan/first{args.plan_episodes}/"
                m.update({pre + k[len("plan/"):]: v for k, v in summarize(first["success"], first).items()})
                m.update({pre + k[len("plan/"):]: v for k, v in summarize_audit(first).items()})
            # held-out split: planning start rows come from the whole recording (LeWM's protocol), so most
            # episodes were seen in training; plan/heldout/* = start in one of the trainer's validation episodes
            if "val_eps" not in locals():
                val_eps = ev.val_episodes(load_dataset(cfg), cfg)
            held = np.isin(res["episode"], val_eps)
            for part, mask in (("heldout", held), ("train_ep", ~held)):
                if mask.any():
                    sub = subset_result(res, mask)
                    m.update({f"plan/{part}/" + k[len("plan/"):]: v for k, v in summarize(sub["success"], sub).items()})
            if "plan/audit/expert_rank" in m:
                print(f"[eval] audit: expert plan beats CEM's in {m['plan/audit/expert_rank']:.0%} of episodes; "
                      f"expert cost = {m['plan/audit/cost_expert_over_onestep']:.1f}x one-step error; CEM plan's "
                      f"dream-vs-reality gap after 1 block {m['plan/audit/gap_k1_over_onestep_success']:.1f}x "
                      f"(successes) vs {m['plan/audit/gap_k1_over_onestep_failure']:.1f}x (failures)", flush=True)
            if "plan/audit/end_q90/failures" in m:
                e = "plan/audit/end_q90/"
                print(f"[eval] end of episode, {m[e + 'failures']} failures: aliasing (note says goal reached) "
                      f"{m[e + 'aliasing']}, dream wrong {m[e + 'dream_wrong']}, both far {m[e + 'both_far']}"
                      f" (yardstick = successes' q90 real cost {m[e + 'yardstick']:.3g})", flush=True)
            if stats:
                if fit_eps & set(int(e) for e in res["episode"]):
                    sys.exit("the planner started from an episode the clean-up was fitted on: refit with this eval's "
                             "--plan-episodes/--plan-seed/--plan-extra")
                m.update(sb.dev_metrics(res, args.plan_episodes))
                m.update(stats[-1].result("snapdiag/plan/"))
                m["snapdiag/plan/s_per_episode"] = res["seconds"] / max(1, len(res["success"]))
                sp = "snapdiag/plan/"
                print(f"[eval] snap-back in the planner: {m.get(sp + 'ms_per_cost_call', float('nan')):.1f} ms per CEM cost call, "
                      f"{m[sp + 's_per_episode']:.1f} s per episode; candidates' final-note spread snapped/plain "
                      f"{m.get(sp + 'cand_spread_ratio', float('nan')):.2f}, elite overlap {m.get(sp + 'elite_overlap', float('nan')):.2f}",
                      flush=True)
            result["seconds"]["planning"] = res["seconds"]
            result["plan_settings"] = plan_settings  # what plan/* was scored on (--precision-only checks it)
            old_prec = result.get("precision")
            if not precision and old_prec and old_prec.get("plan_settings") != plan_settings:
                # plan/precision/* from an earlier call no longer sits on the same episodes as plan/*
                result.pop("precision")
                for k in [k for k in m if k.startswith("plan/precision/")]:
                    del m[k]
                print("[eval] dropped plan/precision/* from an earlier call (other planning settings)", flush=True)
            print("[eval] planning: " + "  ".join(f"{s} {m[f'plan/{s}/success']:.1%} (n={m[f'plan/{s}/n']})"
                                                  for s in ("all", "must_move", "turn_needed")), flush=True)
        if precision:
            # I16: the same checkpoint, episodes and CEM seeding, the goal cost weighted by the imagination's precision
            res = run_planning(policy, precision=precision, precision_mode=args.precision_mode,
                               precision_penalty=args.precision_penalty, **plan_kw)
            write_episodes_csv(res, out / "planning_episodes_precision.csv")
            m.update(precision_keys(summarize(res["success"], res)))
            result["seconds"]["planning_precision"] = res["seconds"]
            result["precision"] = {"file": str(precision), "mode": args.precision_mode,
                                   "penalty": args.precision_penalty, "plan_settings": plan_settings,
                                   "protocol": PRECISION_PROTOCOL}
            print("[eval] planning with precision weights: " + "  ".join(
                f"{s} {m[f'plan/precision/{s}/success']:.1%} (clean {m.get(f'plan/{s}/success', float('nan')):.1%})"
                for s in ("all", "must_move", "turn_needed")), flush=True)
        if distractor is not None and not (precision and args.precision_only):
            # the same checkpoint and episodes with the run's square painted on the planner's
            # observation (following the episode as in training) and an independent one on the goal
            res = run_planning(policy, args.plan_episodes, args.plan_seed, args.plan_batch,
                               args.cache_dir or planner_cache_dir(h5), dataset_name=h5.stem,
                               log=lambda s: print(s, flush=True), distractor=distractor, fovea=fovea,
                               seeding=args.plan_seeding, cem_seed=args.cem_seed, solver_overrides=solver, model_hook=model_hook)
            write_episodes_csv(res, out / "planning_episodes_distractor.csv")
            m.update({"plan/distractor/" + k[len("plan/"):]: v for k, v in summarize(res["success"], res).items()})
            if stats:
                m.update(stats[-1].result("snapdiag/plan_distractor/"))
            result["seconds"]["planning_distractor"] = res["seconds"]
            print("[eval] planning with the distractor: " + "  ".join(
                f"{s} {m[f'plan/distractor/{s}/success']:.1%} (clean {m[f'plan/{s}/success']:.1%})"
                for s in ("all", "must_move", "turn_needed")), flush=True)

        if fovea is not None and args.plan_fovea_goal_current and not (precision and args.precision_only):
            import copy

            ctl = copy.copy(fovea)
            ctl.goal_center = "current"
            res = run_planning(policy, args.plan_episodes, args.plan_seed, args.plan_batch,
                               args.cache_dir or planner_cache_dir(h5), dataset_name=h5.stem,
                               log=lambda s: print(s, flush=True), fovea=ctl,
                               seeding=args.plan_seeding, cem_seed=args.cem_seed, solver_overrides=solver, model_hook=model_hook)
            write_episodes_csv(res, out / "planning_episodes_fovea_goal_current.csv")
            m.update({"plan/fovea_goal_current/" + k[len("plan/"):]: v for k, v in summarize(res["success"], res).items()})
            result["seconds"]["planning_fovea_goal_current"] = res["seconds"]
            print("[eval] planning, goal crop at the current hand: " + "  ".join(
                f"{s} {m[f'plan/fovea_goal_current/{s}/success']:.1%} (recorded hand {m[f'plan/{s}/success']:.1%})"
                for s in ("all", "must_move", "turn_needed")), flush=True)

    if snap is not None:  # the drift rule against the plain eval of the same checkpoint, if it is there
        plain = plain_folder(args, out)
        p = check_plain(args, out, result)
        if p is not None:
            v = sb.snap_verdict(p["metrics"], m, result["snapback"]["settings"])
            both = sb.planning_rows(plain) is not None and sb.planning_rows(out) is not None
            v.update(source=plain.name, same_checkpoint=True, same_planning_episodes=True if both else None)
            result["snapback"]["vs_source"] = v
            print(f"[eval] drift rule vs {plain.name} (same checkpoint and drift clips, same planning episodes: "
                  f"{v['same_planning_episodes']}): {v['verdict']}; "
                  + ", ".join(f"{k} {x:+.3f}" for k, x in v.items() if isinstance(x, float)), flush=True)
        else:
            print(f"[eval] no plain eval at {plain} yet: score it too to get the drift rule side by side", flush=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float))
    print(f"[eval] wrote {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
