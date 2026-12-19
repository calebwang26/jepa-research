"""I22 reality fitness: score the note's directions on the planner's own executed plans.
See src/jepa_research/reality_fitness.py (what is measured) and docs/worker-briefs/reality-fitness.md.

    # 1. GPU: plan the practice rows (positions 200-599), run every plan to its end, save the notes
    python scripts/diag/reality_fitness.py record --policy <run>/checkpoints/weights_epoch_N.pt --out DIR
    # 2. CPU: skill per direction, raw and pca (the pca basis and the expert comparison come from I16's fits)
    python scripts/diag/reality_fitness.py spectrum --record DIR/record_g1.npz \\
        --expert <run>/precision/static.pt --expert-pca <run>/precision/static-pca.pt
    # 3. CPU: which directions each condition cuts, per basis (prints the counts; writes DIR/fit_g1_<basis>.npz)
    python scripts/diag/reality_fitness.py fit --record DIR/record_g1.npz --expert ... --expert-pca ...
    # 4. GPU: plan the test rows (positions 0-199) once per condition; done ones are skipped
    python scripts/diag/reality_fitness.py replan --policy ... --fit DIR/fit_g1_raw.npz --out DIR
    # practice rounds (I23): N start rows of their own per round, never from a protocol or validation episode
    python scripts/diag/reality_fitness.py record --policy ... --out DIR --practice-round 1 --practice-rows 1200
    # 5. generation 2: practise again with the hard weights, refit (cuts add up), plan the test rows again
    python scripts/diag/reality_fitness.py record --policy ... --out DIR --fit DIR/fit_g1_raw.npz
    python scripts/diag/reality_fitness.py fit --record DIR/record_g2_raw.npz --previous DIR/fit_g1_raw.npz --expert ...
    python scripts/diag/reality_fitness.py replan --policy ... --fit DIR/fit_g2_raw.npz --out DIR
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

H5 = "/scratch/cube_single_expert.h5"


def say(s):
    print(s, flush=True)


def check_fit(meta: dict, ckpt: dict, h5id: dict, test_episodes, what: str) -> None:
    """Exit unless the fit (and the expert fit it uses) is this checkpoint's and recording's and saw no test episode."""
    from jepa_research.precision import check_provenance

    for prov in (meta, meta.get("expert_provenance")):
        if prov is None:
            continue
        try:
            check_provenance(prov, test_episodes, ckpt, h5id, what)
        except RuntimeError as e:
            sys.exit(str(e))


def record(a) -> Path:
    from omegaconf import OmegaConf

    from jepa_research import reality_fitness as rf
    from jepa_research.cube_planning import episode_and_step, planner_cache_dir, run_planning, write_episodes_csv
    from jepa_research.precision import (checkpoint_identity, episode_hash, file_sha256, recording_identity, same_checkpoint,
                                         same_recording)
    from jepa_research.proposal import encoder_fingerprint

    a.policy = str(Path(a.policy).expanduser().resolve())  # stable-worldmodel reads a relative path under its own cache
    ckpt, h5id = checkpoint_identity(a.policy), recording_identity(a.h5)
    kw, gen, tag, weights = {}, 1, f"p{a.practice_round}" if a.practice_round else "g1", None
    if bool(a.practice_round) != bool(a.practice_rows) or (a.practice_round and a.fit):
        sys.exit("--practice-round and --practice-rows go together, and not with --fit")
    if a.random_plans:
        if not a.practice_round:
            sys.exit("--random-plans is a control for practice rounds: it needs --practice-round")
        tag, kw = tag + "_random", {"random_plans": True}
    if a.fit:  # generation 2: the planner practises with the hard weights of generation 1
        fit, fm = rf.load_fit(a.fit)
        if fm["generation"] != 1:
            sys.exit(f"{a.fit} is generation {fm['generation']}: the brief stops after generation 2")
        stop_on_odd_cut(rf, fit, a)
        gen, tag = 2, f"g2_{fm['basis']}"
        kw = {"cost_dim_weights": rf.condition_weights(fit, "hard"), "cost_basis": fit["U"]}
        weights = {"fit": str(a.fit), "fit_sha256": file_sha256(a.fit), "condition": "hard", "basis": fm["basis"]}
    out = Path(a.out) / (f"record_{tag}_smoke{a.limit}.npz" if a.limit else f"record_{tag}.npz")
    if out.exists():
        meta = rf.load_record(out)[1]
        why = same_checkpoint(meta["checkpoint_identity"], ckpt) or same_recording(meta["recording"], h5id)
        if not why and (meta["cost_weights"] or {}).get("fit_sha256") != (weights or {}).get("fit_sha256"):
            why = "it was planned with another fit's weights"
        if not why and (meta.get("practice_rows", 0), meta["plan_seed"]) != (a.practice_rows, a.seed):
            why = "it has another number of practice rows or another seed"
        if not why and meta.get("random_plans", False) != a.random_plans:
            why = "one has the planner's own plans, the other random ones"
        if why:
            sys.exit(f"{out} exists and is not this run's: {why}. Use another --out")
        say(f"[record] {out} already done, skipped" + ("" if meta.get("format", 1) >= rf.RECORD_FORMAT else
            " (an older format, without actions and labels: use another --out to record those)"))
        return out
    dev = None
    if a.practice_round:
        where, pos = practice_starts(a)
        num, rows_meta = a.practice_rows, {"practice_round": a.practice_round, "practice_rows": a.practice_rows,
                              **({"random_plans": True} if a.random_plans else {})}
        pos, total = pos[: a.limit or None], len(pos)
        say(f"[record] practice round {a.practice_round}: {total} episodes, none with a protocol row or in the trainer's "
            f"validation split; planning {len(pos)}" + (" (--limit: a smoke test)" if a.limit else ""))
    else:
        dev = rf.dev_positions(a.h5, a.test_rows, a.dev_rows, a.seed)
        where, num = {"extra_eval": a.dev_rows}, a.test_rows
        rows_meta = {"dropped_positions": [int(p) for p in dev["dropped"]]}
    if a.fit:
        check_fit(fm, ckpt, h5id, dev["test_episodes"], "the test rows")
    if dev is not None:
        pos = dev["positions"][: a.limit or None]
        say(f"[record] practice rows {a.test_rows}-{a.test_rows + a.dev_rows - 1}: {len(dev['dropped'])} dropped because their "
            f"episode also holds a test row; planning {len(pos)}" + (" (--limit: a smoke test)" if a.limit else ""))
    img, prints = json.loads(Path(a.policy).with_name("config.json").read_text()), []
    img = int(OmegaConf.select(OmegaConf.create(img), "encoder.image_size") or 224)

    def fingerprint(model):  # whose notes these are: training refuses a record of another encoder
        prints.append(encoder_fingerprint(model, img))
        return model

    # every batch is kept as it is made: a box that is reclaimed loses minutes, and the same command picks up the rest
    parts = out.with_suffix(".parts")
    made_by = {"checkpoint": ckpt["sha256"], "recording": h5id["index_sha256"], "weights": weights, "seed": a.seed,
               "positions": [int(p) for p in pos], "practice_round": a.practice_round, "practice_rows": a.practice_rows,
               **({"random_plans": True} if a.random_plans else {})}  # named only when on: older parts still resume
    kept = [rf.load_record(p, labels=True) for p in sorted(parts.glob("[0-9]" * 5 + ".npz"))]  # not a .tmp.npz
    if any(m != json.loads(json.dumps(made_by)) for _, m in kept):
        sys.exit(f"{parts} holds batches of another recording: use another --out")
    have = np.unique(np.concatenate([r["position"] for r, _ in kept])) if kept else np.zeros(0, int)
    todo = np.setdiff1d(pos, have)
    if len(have):
        say(f"[record] {len(have)} rows were already recorded ({parts}), planning the other {len(todo)}")
    if not len(todo):
        todo = pos[-1:]  # everything was planned but not put together: plan one row again, for the encoder's fingerprint

    def keep(r):
        if not np.isin(r["position"], have).any():
            rf.save_record(parts / f"{int(r['position'].min()):05d}.npz", r, made_by)

    res = run_planning(a.policy, num, a.seed, a.batch, a.cache_dir or planner_cache_dir(a.h5), dataset_name=Path(a.h5).stem,
                       log=say, only=todo, seeding="episode", record=True, model_hook=fingerprint, record_sink=keep, **where, **kw)
    r = res["record"]
    if kept:
        new = ~np.isin(r["position"], have)
        r = {k: np.concatenate([*(x[k] for x, _ in kept), v[new]]) for k, v in r.items()}
        o = np.lexsort((r["plan"], r["position"]))
        r = {k: v[o] for k, v in r.items()}
    ep, step = episode_and_step(a.h5)
    row = (where["start_at"] if a.practice_round else dev["rows"])[r["position"]]
    r.update(row=row, episode=ep[row], start_step=step[row])
    r.update(rf.arrival_flags(r["success_step"], r["plan"]))
    eps = np.unique(r["episode"])
    if dev is not None and np.intersect1d(eps, dev["test_episodes"]).size:
        raise RuntimeError("recorded episodes overlap the test rows' episodes")  # cannot happen: dev_positions drops them
    meta = {"format": rf.RECORD_FORMAT, "generation": gen, "cost_weights": weights, "policy": str(a.policy), "checkpoint_identity": ckpt, "recording": h5id,
            "train_episodes": [int(e) for e in eps], "train_episodes_sha256": episode_hash(eps),  # what a fit on this saw
            "test_rows": a.test_rows, "dev_rows": a.dev_rows, "plan_seed": a.seed, "cem_seed": a.seed, "seeding": "episode",
            **rows_meta, "encoder_fingerprint": prints[0].tolist(), "img_size": img, "limit": a.limit, "seconds": res["seconds"],
            "success_rate": float(np.mean(r["success_step"][r["plan"] == 0] > 0)), "rows_from_parts": len(have)}
    write_episodes_csv(res, out.with_name(out.stem + "_episodes.csv"))  # after a resume: only the rows this call planned
    rf.save_record(out, r, meta)
    shutil.rmtree(parts, ignore_errors=True)
    n = len(r["plan"])
    say(f"[record] wrote {out}: {n} plans from {len(pos)} rows ({len(eps)} episodes); solved {meta['success_rate']:.1%}; "
        f"{int(r['arrived_before'].sum())} plans made after the cube had arrived, {int(r['cut_short'].sum())} that ordinary "
        f"planning would not have finished; {res['seconds'] / 60:.0f} min")
    return out


def practice_starts(a) -> tuple[dict, np.ndarray]:
    """(how run_planning gets the round's rows, their positions). Needs the run's config.yaml for its validation split."""
    from omegaconf import OmegaConf

    from jepa_research import evaluation as ev
    from jepa_research.data import load_dataset
    from jepa_research.practice import practice_rows

    cfg = OmegaConf.load(Path(a.policy).parent.parent / "config.yaml")
    cfg.data.dataset.name = str(a.h5)
    rows, _ = practice_rows(a.h5, a.practice_round, a.practice_rows, a.seed, held_out=ev.val_episodes(load_dataset(cfg), cfg))
    return {"start_at": rows}, np.arange(len(rows))


def load_expert(path, meta, basis: str):
    """An I16 static fit (scripts/precision_fit.py) made on the same checkpoint and recording."""
    from jepa_research.precision import Precision, same_checkpoint, same_recording

    p = Precision.load(path)
    if (p.U is not None) != (basis == "pca"):
        sys.exit(f"{path}: expected a fit with --basis {basis}")
    prov = p.provenance or {}
    why = same_checkpoint(prov.get("checkpoint_identity"), meta["checkpoint_identity"]) or same_recording(
        prov.get("recording"), meta["recording"])
    if why:
        sys.exit(f"{path} does not belong to this record: {why}")
    return p


def bases_and_expert(a, rec, meta):
    """({basis: U}, {basis: expert err / change}, {basis: where it comes from}, {basis: expert fit's provenance})."""
    import torch

    from jepa_research.precision import pca_basis

    H = rec["z"].shape[1]
    bases, expert, source, prov = {"raw": None}, {}, {"raw": "note coordinates"}, {}

    def add(name, p):
        if p.horizon < H:
            sys.exit(f"the {name} expert fit stops at k={p.horizon}; the record needs k={H}")
        expert[name] = {"err": p.var[H - 1].numpy(), "change": None if p.change is None else p.change[H - 1].numpy()}
        prov[name] = p.provenance

    if a.expert:
        add("raw", load_expert(a.expert, meta, "raw"))
    if a.expert_pca:
        p = load_expert(a.expert_pca, meta, "pca")
        bases["pca"], source["pca"] = p.U.numpy(), f"eigenvectors of the dream error on expert clips ({a.expert_pca})"
        add("pca", p)
    else:
        bases["pca"] = pca_basis(torch.from_numpy(rec["zhat"][:, -1] - rec["z"][:, -1])).numpy()
        source["pca"] = ("eigenvectors of the dream error on these same plans: the error looks more concentrated than it "
                         "is, and the halves share the basis; pass --expert-pca for an independent one")
        say("NOTE pca basis: " + source["pca"])
    return bases, expert, source, prov


def spectrum(a) -> dict:
    from jepa_research import reality_fitness as rf

    rec, meta = rf.load_record(a.record)
    bases, expert, source, _ = bases_and_expert(a, rec, meta)
    r = rf.spectrum(rec, bases, expert, n_boot=a.boot, n_splits=a.splits)
    r.update(record=str(a.record), basis_source=source, meta={k: v for k, v in meta.items() if k != "train_episodes"})
    out = Path(a.out) if a.out else Path(a.record).with_name(Path(a.record).stem.replace("record", "spectrum") + ".json")
    out.write_text(json.dumps(r, indent=1))
    say(rf.spectrum_table(r))
    say(f"[spectrum] wrote {out}")
    return r


def stop_on_odd_cut(rf, fit, a) -> None:
    why = rf.odd_cut(fit["cut"])
    if why and not a.allow_odd_cut:
        sys.exit(f"STOPPED: {why}. Look at the spectrum first; --allow-odd-cut plans anyway")
    if why:
        say(f"WARNING (--allow-odd-cut): {why}")


def fit(a) -> list:
    """The cut directions and weights per basis. Prints the counts before anything is re-planned."""
    from jepa_research import reality_fitness as rf

    rec, meta = rf.load_record(a.record)
    gen, prev, pm = meta["generation"], None, None
    if gen == 2:
        if not a.previous:
            sys.exit("a generation-2 record needs --previous fit_g1_<basis>.npz: cuts add up over generations")
        prev, pm = rf.load_fit(a.previous)
        from jepa_research.precision import file_sha256

        if meta["cost_weights"]["fit_sha256"] != file_sha256(a.previous):
            sys.exit(f"{a.record} was not planned with {a.previous}'s weights")
    elif a.previous:
        sys.exit("--previous is for a generation-2 record")
    if prev is None:
        bases, expert, source, prov = bases_and_expert(a, rec, meta)
    else:  # same directions and same expert measurement as generation 1
        n = pm["basis"]
        bases, source, prov = {n: prev["U"]}, {n: pm["basis_source"]}, {n: pm.get("expert_provenance")}
        expert = {}
    paths = []
    for name, U in bases.items():
        f = rf.fit_selection(rec, U, expert.get(name), None if prev is None else prev["cut"])
        if prev is not None:
            f["expert_skill"] = prev["expert_skill"]
        D, n, why = len(f["cut"]), int(f["cut"].sum()), rf.odd_cut(f["cut"])
        path = Path(a.record).with_name(f"fit_g{gen}_{name}" + (f"_smoke{meta['limit']}" if meta["limit"] else "") + ".npz")
        keep = ("policy", "checkpoint_identity", "recording", "train_episodes", "train_episodes_sha256", "test_rows",
                "plan_seed", "limit")
        rf.save_fit(path, f, {**{k: meta[k] for k in keep}, "generation": gen, "basis": name, "basis_source": source[name],
                              "record": str(a.record), "expert_provenance": prov.get(name) if f["expert_skill"] is not None
                              or (U is not None and name in prov) else None, "n_cut": n})
        x = f["expert_skill"]
        say(f"[fit] generation {gen}, basis {name}: the hard rule cuts {n} of {D}"
            + (f" ({n - int(prev['cut'].sum())} new)" if prev is not None else "")
            + f" (skill <= 0 over all plans: {int((f['skill'] <= 0).sum())}"
            + (f"; on expert clips: {int((x <= 0).sum())})" if x is not None else "; no expert clips given)"))
        if prev is not None and n == int(prev["cut"].sum()):
            say("[fit]   nothing new fails: the brief stops here, generation 2 would repeat generation 1")
        if why:
            say(f"[fit]   {why}: replan will stop unless --allow-odd-cut")
        say(f"[fit]   wrote {path}")
        paths.append(path)
    return paths


def replan(a) -> dict:
    """Plan the test rows with each condition's goal cost. Same episodes, seeds and CEM as the protocol score."""
    import hashlib

    from jepa_research import reality_fitness as rf
    from jepa_research.cube_planning import (end_split, planner_cache_dir, planning_starts, run_planning, subset_masks,
                                             summarize, summarize_audit, write_episodes_csv)
    from jepa_research.precision import checkpoint_identity, recording_identity

    a.policy = str(Path(a.policy).expanduser().resolve())
    fit, meta = rf.load_fit(a.fit)
    conds = [c for c in a.conditions.split(",") if c]
    bad = [c for c in conds if c not in rf.CONDITIONS]
    if bad:
        sys.exit(f"unknown condition(s) {', '.join(bad)}: choose from {', '.join(rf.CONDITIONS)}")
    if meta["limit"] and not a.limit:
        sys.exit(f"{a.fit} comes from a smoke-test record ({meta['limit']} rows): only usable with --limit")
    ckpt, h5id = checkpoint_identity(a.policy), recording_identity(a.h5)
    n, seed = meta["test_rows"], meta["plan_seed"]
    check_fit(meta, ckpt, h5id, np.unique(planning_starts(a.h5, n, seed)[1]), f"the test rows 0-{n - 1}")
    stop_on_odd_cut(rf, fit, a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store = out / (f"replan_smoke{a.limit}.json" if a.limit else "replan.json")
    setting = {"checkpoint_sha256": ckpt["sha256"], "recording_sha256": h5id["index_sha256"], "test_rows": n, "seed": seed}
    done = json.loads(store.read_text()) if store.exists() else {"setting": setting, "runs": {}}
    if done["setting"] != setting:
        sys.exit(f"{store} belongs to another checkpoint, recording or row list: use another --out")
    pre = f"g{meta['generation']}_{meta['basis']}_"
    jobs = []  # (name, weights); uniform is shared by every basis and generation
    for c in conds:
        for s in range(a.random_seeds) if c == "random" else (0,):
            try:
                w = rf.condition_weights(fit, c, s)
            except ValueError as e:
                sys.exit(str(e))
            jobs.append(("uniform" if c == "uniform" else pre + c + (str(s) if c == "random" else ""), w))
    for name, w in jobs:
        digest = None if w is None else hashlib.sha256(w.tobytes() + (b"" if fit["U"] is None else fit["U"].tobytes())).hexdigest()
        if name in done["runs"]:
            if done["runs"][name]["weights_sha256"] != digest:
                sys.exit(f"{store} has {name} from another fit: use another --out")
            say(f"[replan] {name} already done, skipped")
            continue
        if w is not None and (w == w[0]).all():
            say(f"[replan] {name} cuts nothing: it is the uniform condition, skipped")
            continue
        kw = {} if w is None else {"cost_dim_weights": w, "cost_basis": fit["U"]}  # uniform: the unmodified planner
        if a.limit:
            kw["only"] = np.arange(a.limit)
        res = run_planning(a.policy, n, seed, a.batch, a.cache_dir or planner_cache_dir(a.h5), dataset_name=Path(a.h5).stem,
                           log=say, audit=True, seeding="episode", **kw)
        write_episodes_csv(res, out / f"planning_{name}{f'_smoke{a.limit}' if a.limit else ''}.csv")
        m = {**summarize(res["success"], res), **summarize_audit(res)}
        # "was the dream wrong?" in LeWM's plain cost, so the conditions are measured with one ruler
        plain = res if w is None else {**res, "pred_end_cost": res["pred_end_plain"], "real_end_cost": res["real_end_plain"]}
        m.update(end_split(plain, 0.9, prefix="end_plain/"))
        masks = subset_masks(res["move_cm"], res["goal_yaw_change_deg"])
        yaw = np.asarray(res["final_yaw_err_deg"], float)
        done["runs"][name] = {"weights_sha256": digest, "n_zero": 0 if w is None else int((w == 0).sum()),
                              "success": [int(x) for x in res["success"]],
                              "pose15": [int(x) for x in np.asarray(res["success"], bool) & (yaw <= 15)],
                              "masks": {k: [int(x) for x in v] for k, v in masks.items()}, "metrics": m,
                              "seconds": res["seconds"]}
        tmp = store.with_suffix(".tmp")
        tmp.write_text(json.dumps(done, indent=1, default=float))
        tmp.replace(store)
        say(f"[replan] {name}: {m['plan/all/success']:.1%} ({res['seconds'] / 60:.0f} min)")
    done["paired"] = compare(rf, done["runs"])
    store.write_text(json.dumps(done, indent=1, default=float))
    say(replan_table(done))
    say(f"[replan] wrote {store}")
    return done


def compare(rf, runs: dict) -> dict:
    """Every condition against uniform, and against the random mask(s) of its own basis and generation."""
    out = {}
    for name, r in runs.items():
        if name == "uniform":
            continue
        against = ["uniform"] + [o for o in runs if o != name and "_random" in o and o.split("_")[:2] == name.split("_")[:2]]
        for o in against:
            if o not in runs:
                continue
            t = {k: rf.sign_test(r["success"], runs[o]["success"], m) for k, m in r["masks"].items()}
            t["turn_pose15"] = rf.sign_test(r["pose15"], runs[o]["pose15"], r["masks"]["turn_needed"])
            out[f"{name} vs {o}"] = t
    return out


def replan_table(d: dict) -> str:
    pct = lambda x: "  n/a" if x is None or x != x else f"{100 * x:.1f}"  # noqa: E731
    L = ["", f"{'condition':<20}{'cut':>5}{'all':>7}{'must':>7}{'turn':>7}{'pose15':>8}{'expert rank':>13}"
         f"{'failures: dream wrong / aliasing / both far':>46}"]
    for name, r in d["runs"].items():
        m = r["metrics"]
        kinds = " / ".join(str(m.get(f"end_plain/{k}", "n/a")) for k in ("dream_wrong", "aliasing", "both_far"))
        L.append(f"{name:<20}{r['n_zero']:>5}{pct(m.get('plan/all/success')):>7}{pct(m.get('plan/must_move/success')):>7}"
                 f"{pct(m.get('plan/turn_needed/success')):>7}{pct(m.get('plan/turn_needed/success_pose15')):>8}"
                 f"{pct(m.get('plan/audit/expert_rank')):>13}{kinds:>46}")
    L += ["", "paired won / lost (exact two-sided sign test p)"]
    for k, t in d["paired"].items():
        L.append(f"  {k:<40}" + "   ".join(f"{s} {v['won']}/{v['lost']} p={v['p']:.3f}" for s, v in t.items()))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record", help="plan the practice rows and save every plan's imagined and real notes (GPU)")
    p.add_argument("--policy", required=True, help="weights_epoch_N.pt with config.json next to it")
    p.add_argument("--out", required=True, help="folder")
    p.add_argument("--h5", default=H5)
    p.add_argument("--cache-dir", help="planner cache: folder with datasets/<name>.h5 (default: made from --h5)")
    p.add_argument("--batch", type=int, default=10, help="simulators at once; with episode seeding it does not change results")
    p.add_argument("--test-rows", type=int, default=200)
    p.add_argument("--dev-rows", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="only the first N practice rows: a smoke test, own file name")
    p.add_argument("--practice-round", type=int, default=0, help="I23: this round's own start rows instead of 200-599 (practice.py)")
    p.add_argument("--practice-rows", type=int, default=0, help="how many episodes the round has (one start row each)")
    p.add_argument("--random-plans", action="store_true", help="I23 control, with --practice-round: run random first-round "
                   "candidates instead of the plans the model chose (file name ends in _random)")
    p.add_argument("--fit", help="generation 2: plan with this generation-1 fit's hard weights (fit_g1_<basis>.npz)")
    p.add_argument("--allow-odd-cut", action="store_true", help="with --fit: go on although it cuts < 5 or more than half")
    p.set_defaults(fn=record)
    p = sub.add_parser("spectrum", help="skill per direction from a record (CPU)")
    p.add_argument("--record", required=True)
    p.add_argument("--expert", help="I16 static fit, raw basis (<run>/precision/static.pt)")
    p.add_argument("--expert-pca", help="I16 static fit, pca basis (static-pca.pt): also gives the pca basis")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--splits", type=int, default=200)
    p.add_argument("--out", help="json (default: next to the record)")
    p.set_defaults(fn=spectrum)
    p = sub.add_parser("fit", help="which directions each condition cuts, per basis (CPU)")
    p.add_argument("--record", required=True)
    p.add_argument("--expert", help="as for spectrum; needed for the expert condition (raw)")
    p.add_argument("--expert-pca", help="as for spectrum; gives the pca basis and its expert condition")
    p.add_argument("--previous", help="generation 2: the fit the record was planned with; its cuts stay cut")
    p.set_defaults(fn=fit)
    p = sub.add_parser("replan", help="plan the test rows once per condition (GPU)")
    p.add_argument("--policy", required=True)
    p.add_argument("--fit", required=True)
    p.add_argument("--out", required=True, help="folder; one replan.json for all bases and generations")
    p.add_argument("--conditions", default="uniform,hard,soft,random,anti,expert",
                   help="also available: expert_n (as many cuts as hard, chosen on expert clips)")
    p.add_argument("--random-seeds", type=int, default=1, help="how many random masks")
    p.add_argument("--allow-odd-cut", action="store_true", help="plan although the rule cuts < 5 or more than half")
    p.add_argument("--h5", default=H5)
    p.add_argument("--cache-dir")
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--limit", type=int, default=0, help="only the first N test rows: a smoke test, own file names")
    p.set_defaults(fn=replan)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    main()
