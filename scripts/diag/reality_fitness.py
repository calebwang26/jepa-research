"""I22 reality fitness: score the note's directions on the planner's own executed plans.
See src/jepa_research/reality_fitness.py (what is measured) and docs/worker-briefs/reality-fitness.md.

    # 1. GPU: plan the practice rows (positions 200-599), run every plan to its end, save the notes
    python scripts/diag/reality_fitness.py record --policy <run>/checkpoints/weights_epoch_N.pt --out DIR
    # 2. CPU: skill per direction, raw and pca (the pca basis and the expert comparison come from I16's fits)
    python scripts/diag/reality_fitness.py spectrum --record DIR/record_g1.npz \\
        --expert <run>/precision/static.pt --expert-pca <run>/precision/static-pca.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

H5 = "/scratch/cube_single_expert.h5"


def say(s):
    print(s, flush=True)


def record(a) -> Path:
    from jepa_research import reality_fitness as rf
    from jepa_research.cube_planning import planner_cache_dir, run_planning, write_episodes_csv
    from jepa_research.precision import checkpoint_identity, episode_hash, recording_identity, same_checkpoint, same_recording

    out = Path(a.out) / (f"record_g1_smoke{a.limit}.npz" if a.limit else "record_g1.npz")
    a.policy = str(Path(a.policy).expanduser().resolve())  # stable-worldmodel reads a relative path under its own cache
    ckpt, h5id = checkpoint_identity(a.policy), recording_identity(a.h5)
    if out.exists():
        meta = rf.load_record(out)[1]
        why = same_checkpoint(meta["checkpoint_identity"], ckpt) or same_recording(meta["recording"], h5id)
        if why:
            sys.exit(f"{out} exists and is not this run's: {why}. Use another --out")
        say(f"[record] {out} already done, skipped")
        return out
    dev = rf.dev_positions(a.h5, a.test_rows, a.dev_rows, a.seed)
    pos = dev["positions"][: a.limit or None]
    say(f"[record] practice rows {a.test_rows}-{a.test_rows + a.dev_rows - 1}: {len(dev['dropped'])} dropped because their "
        f"episode also holds a test row; planning {len(pos)}" + (" (--limit: a smoke test)" if a.limit else ""))
    res = run_planning(a.policy, a.test_rows, a.seed, a.batch, a.cache_dir or planner_cache_dir(a.h5),
                       dataset_name=Path(a.h5).stem, log=say, only=pos, seeding="episode", extra_eval=a.dev_rows, record=True)
    r = res["record"]
    of = {int(p): i for i, p in enumerate(res["position"])}
    i = np.array([of[int(p)] for p in r["position"]])
    r.update(row=res["row"][i], episode=res["episode"][i], start_step=res["start_step"][i])
    r.update(rf.arrival_flags(r["success_step"], r["plan"]))
    eps = np.unique(r["episode"])
    if np.intersect1d(eps, dev["test_episodes"]).size:
        raise RuntimeError("recorded episodes overlap the test rows' episodes")  # cannot happen: dev_positions drops them
    meta = {"generation": 1, "cost_weights": None, "policy": str(a.policy), "checkpoint_identity": ckpt, "recording": h5id,
            "train_episodes": [int(e) for e in eps], "train_episodes_sha256": episode_hash(eps),  # what a fit on this saw
            "test_rows": a.test_rows, "dev_rows": a.dev_rows, "plan_seed": a.seed, "cem_seed": a.seed, "seeding": "episode",
            "dropped_positions": [int(p) for p in dev["dropped"]], "limit": a.limit, "seconds": res["seconds"],
            "success_rate": float(np.mean(res["success"]))}
    write_episodes_csv(res, out.with_name(out.stem + "_episodes.csv"))
    rf.save_record(out, r, meta)
    n = len(r["plan"])
    say(f"[record] wrote {out}: {n} plans from {len(pos)} rows ({len(eps)} episodes); solved {np.mean(res['success']):.1%}; "
        f"{int(r['arrived_before'].sum())} plans made after the cube had arrived, {int(r['cut_short'].sum())} that ordinary "
        f"planning would not have finished; {res['seconds'] / 60:.0f} min")
    return out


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


def spectrum(a) -> dict:
    from jepa_research import reality_fitness as rf
    from jepa_research.precision import pca_basis

    import torch

    rec, meta = rf.load_record(a.record)
    H = rec["z"].shape[1]
    bases, expert, source = {"raw": None}, {}, {"raw": "note coordinates"}

    def add(name, p):
        if p.horizon < H:
            sys.exit(f"the {name} expert fit stops at k={p.horizon}; the record needs k={H}")
        expert[name] = {"err": p.var[H - 1].numpy(), "change": None if p.change is None else p.change[H - 1].numpy()}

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
    r = rf.spectrum(rec, bases, expert, n_boot=a.boot, n_splits=a.splits)
    r.update(record=str(a.record), basis_source=source, meta={k: v for k, v in meta.items() if k != "train_episodes"})
    out = Path(a.out) if a.out else Path(a.record).with_name(Path(a.record).stem.replace("record", "spectrum") + ".json")
    out.write_text(json.dumps(r, indent=1))
    if not a.expert_pca:
        say("NOTE pca basis: " + source["pca"])
    say(rf.spectrum_table(r))
    say(f"[spectrum] wrote {out}")
    return r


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
    p.set_defaults(fn=record)
    p = sub.add_parser("spectrum", help="skill per direction from a record (CPU)")
    p.add_argument("--record", required=True)
    p.add_argument("--expert", help="I16 static fit, raw basis (<run>/precision/static.pt)")
    p.add_argument("--expert-pca", help="I16 static fit, pca basis (static-pca.pt): also gives the pca basis")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--splits", type=int, default=200)
    p.add_argument("--out", help="json (default: next to the record)")
    p.set_defaults(fn=spectrum)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    main()
