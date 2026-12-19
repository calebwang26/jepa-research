"""Does training with a square make the note more lossy? Notes of the same probe frames, clean and with the square painted.

encode (GPU box):  ddrift_notes.py encode --runs DIR... --square-from CONFIG --h5 H5 --out DIR     one .npz per run
analyze (no GPU):  ddrift_notes.py analyze --dir DIR --out JSON

Frames = eval_run.py's probe frames (250 held-out episodes, every 5th frame). Every run sees the
same frames and the same squares, so baselines that never trained with a square are the yardstick."""
import argparse, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def encode(a):
    import torch
    from omegaconf import OmegaConf
    import jepa_research.evaluation as ev
    from jepa_research.data import load_dataset
    from jepa_research.distractor import Distractor

    sq = Distractor.from_cfg(OmegaConf.load(a.square_from))
    if sq is None:
        sys.exit(f"{a.square_from} has no distractor")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(a.runs[0] / "config.yaml")
    cfg.data.dataset.name = str(a.h5)
    val = ev.val_episodes(load_dataset(cfg), cfg)  # eval_run.py's probe episodes
    eps = np.sort(np.random.default_rng(cfg.data_seed + 3).choice(val, size=min(a.episodes, len(val)), replace=False))
    for run in a.runs:
        c = OmegaConf.load(run / "config.yaml")
        if c.data_seed != cfg.data_seed:
            sys.exit(f"{run.name}: another data_seed, its held-out episodes differ")
        model, _ = ev.load_model(str(ev.pick_checkpoint(run)), torch.device("cuda"))
        clean = ev.encode_frames_h5(model, a.h5, eps, a.stride, c.img_size, "cuda")
        square = ev.encode_frames_h5(model, a.h5, eps, a.stride, c.img_size, "cuda", distractor=sq)
        np.savez_compressed(a.out / f"{run.name}.npz", clean=clean["z"], square=square["z"], episode=clean["episode"],
                            obs=clean["observation"], cube_pos=clean["privileged_block_0_pos"],
                            cube_yaw=clean["privileged_block_0_yaw"], xy=square["distractor_xy"], rgb=square["distractor_rgb"])
        print("[notes]", run.name, clean["z"].shape, flush=True)


def spectrum(z):
    lam = np.linalg.eigvalsh(np.cov(z.T))[::-1].clip(0)
    c = np.cumsum(lam) / lam.sum()
    return {"participation_ratio": lam.sum() ** 2 / (lam ** 2).sum(), "dirs_90": int((c < .9).sum() + 1), "dirs_99": int((c < .99).sum() + 1)}


def explained(x, z, ep, folds=5):
    """Share of the note's total variance a linear map of x predicts, held out by episode (can be slightly below 0)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GroupKFold

    res = np.zeros(len(z))
    base = np.zeros(len(z))
    for tr, te in GroupKFold(folds).split(z, groups=ep):
        res[te] = ((z[te] - LinearRegression().fit(x[tr], z[tr]).predict(x[te])) ** 2).sum(1)
        base[te] = ((z[te] - z[tr].mean(0)) ** 2).sum(1)
    return 1 - res.sum() / base.sum()


def between(z, ep):
    """Share of the note's variance that is constant within an episode: variance of the episode means over the total."""
    _, i, n = np.unique(ep, return_inverse=True, return_counts=True)
    mean = np.stack([np.bincount(i, z[:, k]) for k in range(z.shape[1])], 1) / n[:, None]
    tot = ((z - z.mean(0)) ** 2).sum()
    return ((mean[i] - z.mean(0)) ** 2).sum() / tot


def one(d):
    from jepa_research.evaluation import note_health, probe_targets

    c, s, ep = d["clean"].astype(float), d["square"].astype(float), d["episode"]
    xy, rgb, out = d["xy"].astype(float), d["rgb"].astype(float), {}
    t = probe_targets(d["obs"], d["cube_pos"], d["cube_yaw"])
    state = np.stack([np.asarray(v, float).reshape(len(ep)) for v in t.values()], 1)
    for name, z in (("square", s), ("clean", c)):  # first rows: are the directions missing on clean frames back with a square?
        out[f"{name}/effective_rank"] = note_health(z)["health/effective_rank"]
    for name, z in (("clean", c), ("square", s)):
        out.update({f"{name}/{k}": v for k, v in spectrum(z).items()})
        out[f"{name}/between_episode_share"] = between(z, ep)
        out[f"{name}/var_total"] = z.var(0).sum()
        out[f"{name}/state_explains"] = explained(state, z, ep)
    out["square/colour_explains"] = explained(rgb, s, ep)
    out["square/place_explains"] = explained(xy, s, ep)
    out["clean/colour_explains (chance level)"] = explained(rgb, c, ep)
    # paired: what painting the square does to the note of the SAME frame, against the clean note's variance
    diff = s - c
    out["paired/shift_over_clean_var"] = (diff ** 2).sum(1).mean() / c.var(0).sum()
    out["paired/shift_varying_over_clean_var"] = diff.var(0).sum() / c.var(0).sum()
    out["paired/shift_colour_explains"] = explained(rgb, diff, ep)
    out["paired/shift_place_explains"] = explained(xy, diff, ep)
    # the 3 note directions that follow the colour on square frames: what do they hold on clean frames?
    from sklearn.linear_model import LinearRegression

    q = np.linalg.qr(LinearRegression().fit(rgb, s).coef_)[0]  # 192 x 3
    out["colour_dirs/share_of_square_var"] = (s @ q).var(0).sum() / s.var(0).sum()
    out["colour_dirs/share_of_clean_var"] = (c @ q).var(0).sum() / c.var(0).sum()
    out["colour_dirs/clean_state_explains"] = explained(state, c @ q, ep)
    out["colour_dirs/clean_between_episode_share"] = between(c @ q, ep)
    return {k: float(v) for k, v in out.items()}


def analyze(a):
    res, ref = {}, None
    for p in sorted(a.dir.glob("*.npz")):
        d = dict(np.load(p))
        if ref is None:
            ref = d
        if not ((d["episode"] == ref["episode"]).all() and np.array_equal(d["rgb"], ref["rgb"]) and np.array_equal(d["obs"], ref["obs"])):
            sys.exit(f"{p.name}: other frames or squares than the first run")
        res[p.stem.replace("cube-sigreg-", "")] = one(d)
    a.out.write_text(json.dumps(res, indent=1))
    fam = lambda arm: [r for r in res if re.fullmatch(rf"{arm}-s\d", r)]
    for arm in ("idm", "none"):
        base, dd = fam(arm), fam(f"{arm}-ddrift")
        print(f"\n{'':44s}" + "".join(f"{r:>15s}" for r in dd + base) + "   outside the baselines' range?")
        for k in next(iter(res.values())):
            b = [res[r][k] for r in base]
            flag = ["above" if res[r][k] > max(b) else "below" if res[r][k] < min(b) else "inside" for r in dd] if b else []
            print(f"{k:44s}" + "".join(f"{res[r][k]:15.3f}" for r in dd + base) + "   " + ", ".join(flag))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--runs", nargs="+", type=Path, required=True)
    e.add_argument("--square-from", type=Path, required=True)
    e.add_argument("--h5", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--episodes", type=int, default=250)
    e.add_argument("--stride", type=int, default=5)
    z = sub.add_parser("analyze")
    z.add_argument("--dir", type=Path, required=True)
    z.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"encode": encode, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
