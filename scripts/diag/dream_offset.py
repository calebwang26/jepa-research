"""What does the clean-frame drift of the square-trained models mean? Is the dream wrong by the same vector on every clip
(which the planner's ranking of plans mostly ignores), and does the error lie where the square's colour lives?

dream (GPU box):   dream_offset.py dream --runs DIR... --h5 H5 --out DIR        one .npz of real and imagined notes per run
analyze (no GPU):  dream_offset.py analyze --dir DIR --notes DIR --out JSON     --notes: ddrift_notes.py encode's folder

The clips are eval_run.py's physical-drift clips (validation episodes without the probe episodes), on clean frames. The
first rows of the table repeat eval_run.py's own numbers, so a mistake here shows."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
STEPS = (1, 5, 10)


def dream(a):
    import torch
    from omegaconf import OmegaConf

    import jepa_research.evaluation as ev
    from jepa_research.data import load_dataset, prepare_pixels
    from jepa_research.precision import planner_dream

    cfg = OmegaConf.load(a.runs[0] / "config.yaml")
    cfg.data.dataset.name = str(a.h5)
    if OmegaConf.select(cfg, "data.distractor") is not None:  # runs older than the square have no such key
        cfg.data.distractor.mode = "none"  # clean frames for every run
    val = ev.val_episodes(load_dataset(cfg), cfg)
    probe = np.random.default_rng(cfg.data_seed + 3).choice(val, size=min(250, len(val)), replace=False)
    cfg.num_preds = a.k
    long = load_dataset(cfg)
    idx = ev.drift_clip_indices(long, np.setdiff1d(val, probe), a.clips, cfg.data_seed + 4)
    models = {}
    for run in a.runs:
        c = OmegaConf.load(run / "config.yaml")
        if (c.data_seed, c.history_size, c.img_size) != (cfg.data_seed, cfg.history_size, cfg.img_size):
            sys.exit(f"{run.name}: another data_seed, history or image size")
        models[run.name] = ev.load_model(str(ev.pick_checkpoint(run)), torch.device("cuda"))[0].eval()
    notes = {n: ([], []) for n in models}
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(long, idx.tolist()), batch_size=a.batch, num_workers=2)
    with torch.no_grad():
        for batch in loader:
            px = prepare_pixels(batch["pixels"].to("cuda"), cfg.img_size) if batch["pixels"].dtype == torch.uint8 else batch["pixels"].to("cuda")
            act = torch.nan_to_num(batch["action"].to("cuda").float(), 0.0)
            for n, m in models.items():
                info = m.encode({"pixels": px, "action": act})
                notes[n][0].append(info["emb"].float().cpu().numpy())
                if a.context:  # start like the planner: from the last a.context real notes, same target frames as the filed drift
                    lo = cfg.history_size - a.context
                    pred = planner_dream(m, info["emb"][:, lo:], info["act_emb"][:, lo:], a.context, a.k, cfg.history_size)
                else:
                    pred = ev.open_loop(m, info["emb"], info["act_emb"], cfg.history_size, a.k)
                notes[n][1].append(pred.float().cpu().numpy())
    a.out.mkdir(parents=True, exist_ok=True)
    episode = np.asarray(long.clip_indices)[idx, 0]
    pos, yaw = (x[:, cfg.history_size:] for x in ev.clip_states(long, idx, str(a.h5)))  # the simulator's truth: labels only
    for n, (real, pred) in notes.items():
        np.savez_compressed(a.out / f"{n}.npz", real=np.concatenate(real)[:, cfg.history_size:], pred=np.concatenate(pred), episode=episode, true_pos=pos, true_yaw=yaw)
        print("[dream]", n, np.concatenate(pred).shape, flush=True)


def one(d, notes):
    from sklearn.linear_model import LinearRegression

    from jepa_research.evaluation import StateReader, yaw_gap_deg

    clean, square = notes["clean"].astype(float), notes["square"].astype(float)
    reader = {w: StateReader(z, notes["cube_pos"], notes["cube_yaw"]) for w, z in (("clean", clean), ("square", square))}
    colour = np.linalg.qr(LinearRegression().fit(notes["rgb"].astype(float), square).coef_)[0]  # D x 3, as in ddrift_notes.py
    shift = (square - clean).mean(0)  # what painting a square adds to the note, on average
    shift = shift / max(np.linalg.norm(shift), 1e-12)
    out = {}
    # does a reader fitted on one kind of frame still read the cube on clean frames? (held out by episode: fit on 4/5, read 1/5)
    from sklearn.model_selection import GroupKFold

    truth = np.asarray(notes["cube_pos"]).reshape(len(clean), -1)[:, :3]
    for w, z in (("clean", clean), ("square", square)):
        miss = np.zeros(len(z))
        size = np.zeros(len(z))
        for tr, te in GroupKFold(5).split(z, groups=notes["episode"]):
            r = StateReader(z[tr], notes["cube_pos"][tr], notes["cube_yaw"][tr])
            miss[te] = 100 * np.linalg.norm(r(clean[te])[0] - truth[te], axis=-1)
            size[te] = np.linalg.norm(r.ridge.coef_[:3] / r.scaler.scale_) * 100
        out[f"reader fitted on {w} frames: error on real clean notes, cm"] = miss.mean()
        out[f"reader fitted on {w} frames: cm per unit of note (weight norm)"] = size.mean()

    def drift(read, pred, real):
        (p, y), (q, v) = read(pred), read(real)
        return 100 * np.linalg.norm(p - q, axis=-1).mean(), yaw_gap_deg(y, v).mean()

    for k in STEPS:
        real, pred = d["real"][:, k - 1].astype(float), d["pred"][:, k - 1].astype(float)
        e = pred - real
        mean, total = e.mean(0), (e ** 2).sum(1).mean()
        rest = ((e - mean) ** 2).sum(1).mean()
        r = {"filed": drift(reader["clean"], pred, real), "without the mean vector": drift(reader["clean"], pred - mean, real),
             "reader fitted on square frames": drift(reader["square"], pred, real)}
        for name, (cm, deg) in r.items():
            out[f"k{k}/position cm, {name}"], out[f"k{k}/yaw deg, {name}"] = cm, deg
        out[f"k{k}/error: share that is the mean vector"] = (mean ** 2).sum() / total
        out[f"k{k}/error over note variance"] = total / clean.var(0).sum()
        out[f"k{k}/error over note variance, without the mean vector"] = rest / clean.var(0).sum()
        out[f"k{k}/error: share in the 3 colour directions (chance {3 / e.shape[1]:.3f})"] = ((e @ colour) ** 2).sum(1).mean() / total
        out[f"k{k}/mean vector: share in the 3 colour directions"] = ((mean @ colour) ** 2).sum() / (mean ** 2).sum()
        out[f"k{k}/mean vector: cosine with what a square adds"] = mean @ shift / max(np.linalg.norm(mean), 1e-12)
    return {k: float(v) for k, v in out.items()}


def analyze(a):
    res = {}
    for p in sorted(a.dir.glob("*.npz")):
        res[p.stem.replace("cube-sigreg-", "")] = one(dict(np.load(p)), dict(np.load(a.notes / p.name)))
    a.out.write_text(json.dumps(res, indent=1))
    for arm in ("idm", "none"):
        base = [r for r in res if re.fullmatch(rf"{arm}-s\d", r)]
        dd = [r for r in res if re.fullmatch(rf"{arm}-d(?:drift|fixed|flicker)-s\d", r)]
        print(f"\n{'':62s}" + "".join(f"{r:>15s}" for r in dd + base))
        for k in next(iter(res.values())):
            print(f"{k:62s}" + "".join(f"{res[r][k]:15.3f}" for r in dd + base))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dream")
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--h5", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", type=int, default=1024)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--context", type=int, default=0, help="real notes a dream starts from (the planner: 1); 0 = the filed drift's 3")
    p = sub.add_parser("analyze")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"dream": dream, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
