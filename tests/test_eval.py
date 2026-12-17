"""Evaluation pipeline: drift maths, subset masks, CI formula, checkpoint loading,
and an end-to-end run of scripts/eval_run.py on a tiny fake recording."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research import evaluation as ev
from jepa_research.cube_planning import subset_masks, summarize
from jepa_research.lewm import REPO_ROOT
from jepa_research.train import Trainer

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import eval_summary  # noqa: E402


# ----------------------------------------------------------------------------- drift maths


def tiny_model(smoke_cfg, fake):
    tr = Trainer(smoke_cfg(), data=fake())
    return tr.model.eval()


def test_open_loop_matches_lewm_rollout(smoke_cfg, fake):
    """Our open-loop imagination = LeWM's own rollout (the planner's), step for step."""
    model = tiny_model(smoke_cfg, fake)
    H, steps, B = 3, 4, 2
    g = torch.Generator().manual_seed(0)
    pixels = torch.randn(B, 1, H, 3, 56, 56, generator=g)
    actions = torch.randn(B, 1, H + steps, 10, generator=g)
    with torch.no_grad():
        ref = model.rollout({"pixels": pixels.clone()}, actions.clone(), history_size=H)["predicted_emb"][:, 0]
        info = model.encode({"pixels": pixels[:, 0], "action": actions[:, 0]})
        ours = ev.open_loop(model, info["emb"], info["act_emb"], H, steps + 1)
    torch.testing.assert_close(ours, ref[:, H:])


def test_drift_accumulator_known_values():
    g = torch.Generator().manual_seed(0)
    real = torch.randn(64, 2, 5, generator=g)
    last = torch.randn(64, 5, generator=g)
    acc = ev.DriftAccumulator(2)
    acc.add(real.clone(), real, last)  # perfect prediction
    r = acc.result()
    assert np.allclose(r["model"], 0)
    flat = real.reshape(-1, 5).double()
    spread = (flat - flat.mean(0)).pow(2).sum(1).mean().item()
    assert math.isclose(r["spread"], spread, rel_tol=1e-9)
    copy = (last[:, None] - real).double().pow(2).sum(-1).mean(0).numpy() / spread
    assert np.allclose(r["copy_last"], copy)

    acc = ev.DriftAccumulator(1)  # guessing the average real note scores exactly 1
    one = real[:, :1]
    acc.add(one.mean(0, keepdim=True).expand_as(one), one, last)
    assert np.allclose(acc.result()["model"], 1.0)


class CopyLast(torch.nn.Module):
    """A 'predictor' that repeats the last note: its drift must equal copy_last."""

    def encode(self, info):
        px = info["pixels"]
        info["emb"] = px.flatten(2)[..., :4].float()
        info["act_emb"] = info["action"]
        return info

    def predict(self, emb, act_emb):
        return emb[:, -1:].expand_as(emb)


def test_measure_drift_copy_predictor_equals_copy_baseline():
    g = torch.Generator().manual_seed(1)
    batches = [{"pixels": torch.randn(4, 7, 3, 2, 2, generator=g), "action": torch.randn(4, 7, 3, generator=g)}
               for _ in range(3)]
    batches[0]["action"][0, -1] = float("nan")  # episode end: must not poison anything
    r = ev.measure_drift(CopyLast(), batches, history=3, k_max=4, img_size=2, device="cpu")
    assert r["n_clips"] == 12
    assert np.allclose(r["model"], r["copy_last"]) and np.isfinite(r["model"]).all()


# ----------------------------------------------------------------------------- planning subsets


def test_subset_masks_reproduce_phase1_counts():
    """On the Phase 1 per-episode file: 125 must-move episodes at 38% (README), and the
    turn table's 27 + 21 episodes above 5 degrees."""
    rows = list(csv.DictReader(open(REPO_ROOT / "results/phase1/cube_planning/episodes_lewm.csv")))
    move = np.array([float(r["move_cm"]) for r in rows])
    turn = np.array([float(r["goal_yaw_change_deg"]) for r in rows])
    succ = np.array([int(r["success"]) for r in rows])
    masks = subset_masks(move, turn)
    assert masks["all"].sum() == 200 and masks["must_move"].sum() == 125
    assert masks["turn_needed"].sum() == 27 + 21
    s = summarize(succ, {"move_cm": move, "goal_yaw_change_deg": turn})
    assert round(s["plan/all/success"], 3) == 0.61 and round(s["plan/must_move/success"], 2) == 0.38
    assert s["plan/turn_needed/n"] == 48 and s["plan/turn_needed/success"] < 0.2


def test_subset_masks_edges():
    m = subset_masks([4.0, 4.01, 10, 10], [50, 50, 5.0, 5.01])
    assert m["must_move"].tolist() == [False, True, True, True]
    assert m["turn_needed"].tolist() == [False, True, False, True]  # a turn without a move is a free win


# ----------------------------------------------------------------------------- CI and summary


def test_mean_ci_t_distribution():
    mu, h, n = eval_summary.mean_ci([1.0, 2.0, 3.0])
    assert (mu, n) == (2.0, 3) and math.isclose(h, 4.302652729911275 / math.sqrt(3), rel_tol=1e-9)
    assert eval_summary.mean_ci([0.5]) == (0.5, None, 1)
    assert eval_summary.mean_ci([1.0, float("nan"), 3.0])[2] == 2


def write_metrics(folder, name, arm, seed, **metrics):
    d = folder / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"name": name, "arm": arm, "seed": seed, "metrics": metrics}))


def test_summary_table_and_drift_rule(tmp_path):
    for s in range(3):
        write_metrics(tmp_path, f"cube-sigreg-none-s{s}", "cube-sigreg-none", s,
                      **{"probe/rotation_mean/linear": 0.1 + 0.01 * s, "drift/k10/model": 0.5, "plan/all/success": 0.6})
        write_metrics(tmp_path, f"cube-sigreg-idm-s{s}", "cube-sigreg-idm", s,
                      **{"probe/rotation_mean/linear": 0.2, "drift/k10/model": 0.4 + 0.01 * s, "plan/all/success": 0.62})
        write_metrics(tmp_path, f"cube-sigreg-none-sur-s{s}", "cube-sigreg-none-sur", s,
                      **{"probe/rotation_mean/linear": 0.4, "drift/k10/model": 0.45, "plan/all/success": 0.7})
    md = eval_summary.summarize(tmp_path)
    assert "70.0 ± 0.0" in md and "cube-sigreg-none (seeds 0,1,2)" in md
    lines = [l for l in md.splitlines() if l.startswith("- cube-sigreg-none-sur vs")]
    assert len(lines) == 2
    assert "ok by the drift rule" in next(l for l in lines if "vs cube-sigreg-none:" in l)
    assert "not a win" in next(l for l in lines if "vs cube-sigreg-idm:" in l)  # probes up, drift 0.45 > 0.41


def test_arm_and_seed():
    assert ev.arm_and_seed("cube-sigreg-idm-evo-rs-s2") == ("cube-sigreg-idm-evo-rs", 2)
    assert ev.arm_and_seed("quentinll--lewm-cube") == ("quentinll--lewm-cube", None)


# ----------------------------------------------------------------------------- checkpoints


def test_load_model_from_epoch_weights_and_resume(smoke_cfg, fake, tmp_path):
    tr = Trainer(smoke_cfg(), data=fake(), run_dir=tmp_path)
    tr.save(mid_epoch=True)
    assert ev.pick_checkpoint(tmp_path).name == "resume.pt"
    tr.epoch = 1
    tr.save()
    assert ev.pick_checkpoint(tmp_path).name == "weights_epoch_1.pt"
    tr.model.eval()
    batch = next(iter(tr.data.val))
    with torch.no_grad():
        want = tr.model.encode(dict(batch))["emb"]
    for f in ("weights_epoch_1.pt", "resume.pt"):
        model, info = ev.load_model(tmp_path / "checkpoints" / f)
        assert info["partial"] == (f == "resume.pt")
        with torch.no_grad():
            torch.testing.assert_close(model.encode(dict(batch))["emb"], want)
    # resume.pt exported for the planner loads with stable-worldmodel's loader
    from stable_worldmodel.wm.utils import load_pretrained

    model, _ = ev.load_model(tmp_path / "checkpoints" / "resume.pt")
    cfg = json.loads((tmp_path / "checkpoints" / "config.json").read_text())
    p = ev.export_weights(model, cfg, tmp_path / "exp")
    assert p.is_absolute()
    with torch.no_grad():
        torch.testing.assert_close(load_pretrained(str(p)).eval().encode(dict(batch))["emb"], want)


# ----------------------------------------------------------------------------- end to end


def make_cube_like_h5(path, n_eps=12, ep_len=60, hw=32, seed=0):
    """A small recording with Cube's columns (pixels, action, observation, cube pose)."""
    rng = np.random.default_rng(seed)
    n = n_eps * ep_len
    off = np.arange(n_eps) * ep_len
    act = rng.normal(size=(n, 5)).astype(np.float32)
    act[off + ep_len - 1] = np.nan
    with h5py.File(path, "w") as f:
        f.create_dataset("pixels", data=rng.integers(0, 256, (n, hw, hw, 3), dtype=np.uint8),
                         chunks=(1, hw, hw, 3), **hdf5plugin.Blosc(cname="lz4", clevel=5))
        f.create_dataset("action", data=act)
        f.create_dataset("observation", data=rng.normal(size=(n, 28)).astype(np.float32))
        f.create_dataset("privileged_block_0_pos", data=rng.normal(size=(n, 3)).astype(np.float32))
        f.create_dataset("privileged_block_0_yaw", data=rng.uniform(-3, 3, size=(n, 1)).astype(np.float32))
        f.create_dataset("ep_len", data=np.full(n_eps, ep_len, dtype=np.int32))
        f.create_dataset("ep_offset", data=off.astype(np.int64))
    return path


def test_eval_run_end_to_end(smoke_cfg, tmp_path):
    h5 = make_cube_like_h5(tmp_path / "cube_like.h5")
    cfg = smoke_cfg(f"data.dataset.name={h5}", "data.dataset.frameskip=3", "img_size=32",
                    "data.dataset.keys_to_load=[pixels,action,observation]",
                    "data.dataset.keys_to_cache=[action,observation]", "data.train_split=0.5",
                    "run_name=cube-sigreg-none-s3")
    run = tmp_path / "cube-sigreg-none-s3"
    tr = Trainer(cfg, run_dir=run)
    tr.epoch = 1
    tr.save()
    OmegaConf.save(cfg, run / "config.yaml")
    out = tmp_path / "eval"
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_run.py"), "--run", str(run), "--out", str(out),
                          "--skip-planning", "--probe-episodes", "6", "--probe-stride", "3", "--probe-readers", "linear,knn",
                          "--drift-clips", "16", "--drift-k", "3", "--drift-batch", "8", "--device", "cpu"],
                         capture_output=True, text=True, cwd=REPO_ROOT)
    assert res.returncode == 0, res.stderr[-3000:]
    # a second call that adds nothing must keep the first call's results (parts run as separate processes)
    res2 = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_run.py"), "--run", str(run), "--out", str(out),
                           "--skip-planning", "--skip-probes", "--skip-drift", "--device", "cpu"],
                          capture_output=True, text=True, cwd=REPO_ROOT)
    assert res2.returncode == 0, res2.stderr[-3000:]
    r = json.loads((out / "cube-sigreg-none-s3" / "metrics.json").read_text())
    assert (r["arm"], r["seed"], r["epoch"], r["partial"]) == ("cube-sigreg-none", 3, 1, False)
    m = r["metrics"]
    assert {"drift/k1/model", "drift/k3/copy_last", "health/effective_rank", "probe/cube_yaw_cos4x/knn",
            "probe/rotation_mean/linear"} <= set(m)
    assert r["drift_clips"] == 16 and all(np.isfinite(v) for v in m.values())
    # probes only ever see held-out (validation) episodes
    data = Trainer(cfg, run_dir=tmp_path / "x").data
    from jepa_research.data import load_dataset

    val = set(ev.val_episodes(load_dataset(cfg), cfg))
    assert len(val) == data.n_val_episodes == 6
    assert set(r["probe_episodes"]) <= val and len(r["probe_episodes"]) == 6
    assert (out / "cube-sigreg-none-s3" / "drift.csv").exists()


def test_video_episodes_are_fixed_and_cover_both_subsets():
    rows = list(csv.DictReader(open(REPO_ROOT / "results/phase1/cube_planning/episodes_lewm.csv")))
    move = np.array([float(r["move_cm"]) for r in rows])
    turn = np.array([float(r["goal_yaw_change_deg"]) for r in rows])
    from jepa_research.cube_planning import pick_video_episodes

    pos = pick_video_episodes({"move_cm": move, "goal_yaw_change_deg": turn})
    m = subset_masks(move, turn)
    assert len(pos) == 6 and m["turn_needed"][pos].sum() == 3 and (m["must_move"] & ~m["turn_needed"])[pos].sum() == 3


def test_planner_cache_dir(tmp_path):
    from jepa_research.cube_planning import planner_cache_dir

    (tmp_path / "cube.h5").write_bytes(b"x")
    root = Path(planner_cache_dir(tmp_path / "cube.h5"))
    assert (root / "datasets" / "cube.h5").read_bytes() == b"x"
    assert planner_cache_dir(tmp_path / "cube.h5") == str(root)  # idempotent
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "a.h5").write_bytes(b"y")
    assert planner_cache_dir(tmp_path / "datasets" / "a.h5") == str(tmp_path.resolve())


def test_summary_arm_notes(tmp_path):
    write_metrics(tmp_path, "cube-sigreg-idm-sur-s0", "cube-sigreg-idm-sur", 0, **{"plan/all/success": 0.5})
    (tmp_path / "arm_notes.json").write_text(json.dumps({"cube-sigreg-idm-sur": "old rule, 1 seed", "unused": "x"}))
    md = eval_summary.summarize(tmp_path)
    assert "- **cube-sigreg-idm-sur**: old rule, 1 seed" in md and "unused" not in md
