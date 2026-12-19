"""How much of the note does the square take? Measured by swapping, not by a fit: the same frame with another colour, with
another place, or another frame under the same square. Each share = mean squared change of the note / 2 / its total variance
(the "total effect": everything that depends on that factor, alone or together with the others, so shares can add to > 1).

    ddrift_swap.py --runs DIR... --square-from CONFIG --h5 H5 --out JSON      (GPU)"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    import h5py
    import hdf5plugin  # noqa: F401
    import torch
    from omegaconf import OmegaConf

    import jepa_research.evaluation as ev
    from jepa_research.data import load_dataset, prepare_pixels
    from jepa_research.distractor import Distractor

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--square-from", type=Path, required=True)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=2000)
    a = ap.parse_args()
    sq = Distractor.from_cfg(OmegaConf.load(a.square_from))
    cfg = OmegaConf.load(a.runs[0] / "config.yaml")
    cfg.data.dataset.name = str(a.h5)
    val = ev.val_episodes(load_dataset(cfg), cfg)
    rng = np.random.default_rng(0)
    with h5py.File(a.h5, "r") as f:
        lens, offs = f["ep_len"][:], f["ep_offset"][:]
        e = np.sort(rng.choice(val, a.frames, replace=len(val) < a.frames))
        rows = offs[e] + rng.integers(0, lens[e])
        px = np.stack([f["pixels"][int(r)] for r in rows])
    # every draw is a square as training could show it: the colour of one episode, the place of another episode and step
    far = int(max(lens.size, e.max() + 1))
    draw = lambda: (np.stack([sq.state(int(k), np.array([int(s)]))[0][0] for k, s in zip(rng.integers(far, 9 * far, a.frames), rng.integers(0, 200, a.frames))]),  # noqa: E731
                    np.stack([sq.state(int(k), np.array([0]))[1][0] for k in rng.integers(far, 9 * far, a.frames)]))
    (xy, rgb), (xy2, rgb2) = draw(), draw()
    other = np.roll(np.arange(a.frames), a.frames // 2)  # another episode's frame
    paint = lambda p, x, c: np.concatenate([sq.draw(p[i:i + 1], x[i:i + 1], c[i:i + 1]) for i in range(len(p))])  # noqa: E731
    sets = {"base": paint(px, xy, rgb), "colour": paint(px, xy, rgb2), "place": paint(px, xy2, rgb), "scene": paint(px[other], xy, rgb)}
    out = {}
    for run in a.runs:
        model = ev.load_model(str(ev.pick_checkpoint(run)), torch.device("cuda"))[0]
        z = {}
        with torch.no_grad():
            for k, x in sets.items():
                z[k] = np.concatenate([model.encode({"pixels": prepare_pixels(torch.from_numpy(x[i:i + 250]).to("cuda").permute(0, 3, 1, 2), cfg.img_size)[:, None]})
                                       ["emb"][:, 0].float().cpu().numpy() for i in range(0, len(x), 250)]).astype(float)
        tot = z["base"].var(0).sum()
        out[run.name.replace("cube-sigreg-", "")] = r = {k: float(((z[k] - z["base"]) ** 2).sum(1).mean() / 2 / tot) for k in ("colour", "place", "scene")}
        print("[swap]", run.name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
