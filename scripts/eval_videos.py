"""Before/after videos of one arm planning in the Cube simulator.

BEFORE = the model built with the run's config and seed but never trained;
AFTER  = the run's final checkpoint. Both plan the same 6 episodes from the
seed-42 evaluation list (3 that need the cube turned, 3 that need it moved
without a turn), shown back to back. Each episode: before on top, after below;
each row is stable-worldmodel's panel (agent | expert recording | goal), with a
label and SUCCESS / FAIL.

    python scripts/eval_videos.py --run /scratch/outputs/cube-sigreg-none-s0
writes results/phase3/eval/videos/<arm>.mp4
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from jepa_research import evaluation as ev  # noqa: E402
from jepa_research.cube_planning import pick_video_episodes, planner_cache_dir, run_planning  # noqa: E402

PHASE1_LIST = ROOT / "results/phase1/cube_planning/episodes_lewm.csv"  # the seed-42 list, in order


def video_positions() -> list[int]:
    rows = list(csv.DictReader(open(PHASE1_LIST)))
    facts = {"move_cm": np.array([float(r["move_cm"]) for r in rows]),
             "goal_yaw_change_deg": np.array([float(r["goal_yaw_change_deg"]) for r in rows])}
    return pick_video_episodes(facts)


def untrained_weights(ckpt_dir: Path, seed: int, folder: Path) -> Path:
    from jepa_research.lewm import build_model
    from jepa_research.train import seed_everything

    model_cfg = json.loads((ckpt_dir / "config.json").read_text())
    seed_everything(seed)
    model = build_model(OmegaConf.create(model_cfg)).eval()
    return ev.export_weights(model, model_cfg, folder)


def read_mp4(path: Path) -> list[np.ndarray]:
    import imageio

    r = imageio.get_reader(str(path))
    frames = [np.asarray(f) for f in r]
    r.close()
    return frames


def banner(width: int, text: str, ok: bool | None, height: int = 28) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    d.text((8, 5), text, fill=(30, 30, 30), font=font)
    if ok is not None:
        mark, color = ("SUCCESS", (20, 130, 60)) if ok else ("FAIL", (200, 40, 40))
        b = d.textbbox((0, 0), mark, font=font)
        d.text((width - (b[2] - b[0]) - 10, 5), mark, fill=color, font=font)
    return np.asarray(img)


def compose(before: list, after: list, ok_before: bool, ok_after: bool, title: str) -> list[np.ndarray]:
    w = before[0].shape[1]
    T = max(len(before), len(after))
    top_b = banner(w, "before training (untrained model)", ok_before)
    bot_b = banner(w, "after training (final checkpoint)", ok_after)
    head = banner(w, title, None)
    out = []
    for t in range(T):
        out.append(np.concatenate([head, top_b, before[min(t, len(before) - 1)], bot_b, after[min(t, len(after) - 1)]]))
    return out + [out[-1]] * 15  # hold the last frame for a second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", help="default: the latest finished epoch")
    ap.add_argument("--cache-dir", help="folder of cube_single_expert.h5 (default: the run's data folder)")
    ap.add_argument("--out", default="results/phase3/eval/videos")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = OmegaConf.load(run / "config.yaml")
    arm, _ = ev.arm_and_seed(cfg.run_name)
    h5 = Path(str(cfg.data.dataset.name)).expanduser()
    cache = args.cache_dir or planner_cache_dir(h5)
    ckpt = Path(args.ckpt) if args.ckpt else ev.pick_checkpoint(run)
    work = Path(args.out) / f"_work_{arm}"
    positions = video_positions()
    print(f"[videos] {arm}: episodes at positions {positions} of the seed-42 list", flush=True)

    policies = {"before": str(untrained_weights(ckpt.parent, cfg.seed, work / "before_weights"))}
    if ckpt.name == "resume.pt":
        model, _ = ev.load_model(ckpt)
        policies["after"] = str(ev.export_weights(model, json.loads((ckpt.parent / "config.json").read_text()), work / "after_weights"))
    else:
        policies["after"] = str(ckpt.resolve())

    from jepa_research.fovea import Fovea

    fovea = Fovea.from_cfg(cfg)  # I07: a fovea run's model (before and after) needs every frame's crop centre
    res = {}
    for which, policy in policies.items():
        res[which] = run_planning(policy, 200, 42, batch=len(positions), cache_dir=cache, dataset_name=h5.stem,
                                  video_dir=work / which, log=lambda s: print(s, flush=True), only=positions,
                                  fovea=fovea)
        torch.cuda.empty_cache()

    frames = []
    for i, p in enumerate(positions):
        b = read_mp4(work / "before" / "batch0" / f"env_{i}.mp4")
        a = read_mp4(work / "after" / "batch0" / f"env_{i}.mp4")
        r = res["after"]
        title = (f"{arm}  |  episode {int(r['episode'][i])}: move {r['move_cm'][i]:.0f} cm, "
                 f"turn {r['goal_yaw_change_deg'][i]:.0f} deg")
        frames += compose(b, a, bool(res["before"]["success"][i]), bool(r["success"][i]), title)

    import imageio

    out = Path(args.out) / f"{arm}.mp4"
    h, w = frames[0].shape[:2]
    pad = lambda f: np.pad(f, ((0, -h % 16), (0, -w % 16), (0, 0)), constant_values=255)  # noqa: E731
    wr = imageio.get_writer(str(out), fps=15, codec="libx264", quality=6)
    for f in frames:
        wr.append_data(pad(f))
    wr.close()
    summary = {w_: [bool(x) for x in res[w_]["success"]] for w_ in res}
    (Path(args.out) / f"{arm}.json").write_text(json.dumps({"positions": positions, "success": summary}, indent=2))
    print(f"[videos] wrote {out} ({out.stat().st_size / 1e6:.1f} MB); success before {summary['before']}, after {summary['after']}")


if __name__ == "__main__":
    main()
