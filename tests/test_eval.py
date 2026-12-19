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
    (d / "metrics.json").write_text(json.dumps({"name": name, "arm": arm, "seed": seed, "plan_seeding": {"seeding": "episode"}, "metrics": metrics}))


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


def test_summary_flags_when_the_two_drift_measures_disagree(tmp_path):
    for s in range(2):
        write_metrics(tmp_path, f"cube-sigreg-none-s{s}", "cube-sigreg-none", s,
                      **{"probe/rotation_mean/linear": 0.1, "drift/k10/model": 0.03, "pdrift/k10/pos_self_cm/model": 2.0,
                         "pdrift/k10/pos_cm/model": 2.0})
        write_metrics(tmp_path, f"cube-sigreg-none-x-s{s}", "cube-sigreg-none-x", s,  # normalized worse, cm better
                      **{"probe/rotation_mean/linear": 0.2, "drift/k10/model": 0.05, "pdrift/k10/pos_self_cm/model": 1.5,
                         "pdrift/k10/pos_cm/model": 9.0})  # (a) worse: must not decide the verdict
    md = eval_summary.summarize(tmp_path)
    line = next(l for l in md.splitlines() if l.startswith("- cube-sigreg-none-x vs"))
    assert "drift k=10 +0.020: **not a win**" in line
    assert "imagination drift in cube position k=10 -0.50 cm: ok by the drift rule" in line and "disagree" in line
    assert "| pdrift/k10/pos_cm/model |" in md and "| pdrift/k10/pos_self_cm/model |" in md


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
                          "--skip-planning", "--probe-episodes", "4", "--probe-stride", "3", "--probe-readers", "linear,knn",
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
    assert set(r["probe_episodes"]) <= val and len(r["probe_episodes"]) == 4
    assert (out / "cube-sigreg-none-s3" / "drift.csv").exists()
    # drift in physical units: reader fitted on the probe episodes, scored on OTHER held-out episodes
    assert {"pdrift/k1/pos_cm/model", "pdrift/k3/pos_cm/reader", "pdrift/k3/pos_self_cm/copy_last",
            "pdrift/k2/yaw_self_deg/model"} <= set(m)
    assert r["state_drift_clips"] > 0 and set(r["state_drift_episodes"]) <= val
    assert not set(r["state_drift_episodes"]) & set(r["probe_episodes"])
    # a drift-only rescore (no probes in that call) rebuilds the same reader: same numbers
    res3 = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_run.py"), "--run", str(run), "--out", str(out),
                           "--skip-planning", "--skip-probes", "--probe-episodes", "4", "--probe-stride", "3",
                           "--drift-clips", "16", "--drift-k", "3", "--drift-batch", "8", "--device", "cpu"],
                          capture_output=True, text=True, cwd=REPO_ROOT)
    assert res3.returncode == 0, res3.stderr[-3000:]
    m3 = json.loads((out / "cube-sigreg-none-s3" / "metrics.json").read_text())["metrics"]
    assert m3["probe/rotation_mean/linear"] == m["probe/rotation_mean/linear"]
    for k in ("drift/k3/model", "pdrift/k3/pos_cm/model", "pdrift/k3/yaw_self_deg/model"):
        assert m3[k] == pytest.approx(m[k], rel=1e-5), k


def test_clip_states_read_the_loaders_frames(smoke_cfg, tmp_path):
    h5 = make_cube_like_h5(tmp_path / "cube_like.h5")
    with h5py.File(h5, "a") as f:  # cube x position = row number, so we can see which rows were read
        pos = f["privileged_block_0_pos"][:]
        pos[:, 0] = np.arange(len(pos))
        f["privileged_block_0_pos"][:] = pos
        px = f["pixels"][:]
    cfg = smoke_cfg(f"data.dataset.name={h5}", "data.dataset.frameskip=3", "img_size=32", "num_preds=4",
                    "data.dataset.keys_to_load=[pixels,action,observation]",
                    "data.dataset.keys_to_cache=[action,observation]")
    from jepa_research.data import load_dataset

    ds = load_dataset(cfg)
    idx = np.array([0, 5, len(ds) - 1])
    true_pos, yaw = ev.clip_states(ds, idx, h5)
    assert true_pos.shape == (3, cfg.history_size + 4, 3) and yaw.shape == true_pos.shape[:2]
    for j, i in enumerate(idx):
        rows = true_pos[j, :, 0].astype(int)
        assert np.array_equal(ds[int(i)]["pixels"].permute(0, 2, 3, 1).numpy(), px[rows])
        ep, start = ds.clip_indices[int(i)]
        assert rows[0] == ep * 60 + start and np.all(np.diff(rows) == 3)


def test_state_reader_and_drift_units():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 8))
    pos = z[:, :3] @ rng.normal(size=(3, 3)) * 0.05
    yaw = rng.uniform(-np.pi, np.pi, len(z))
    z[:, 3], z[:, 4] = np.cos(4 * yaw), np.sin(4 * yaw)  # (cos 4y, sin 4y) exactly linear in the note
    read = ev.StateReader(z, pos, yaw)
    p, y = read(z[:50])
    assert np.abs(p - pos[:50]).max() < 1e-3 and ev.yaw_gap_deg(y, yaw[:50]).max() < 5
    assert ev.yaw_gap_deg(np.radians(89.0), 0.0) == pytest.approx(1.0)
    assert ev.yaw_gap_deg(np.radians(45.0), 0.0) == pytest.approx(45.0)

    # stub reader: position = first 3 slots (m), yaw = slot 3 (rad)
    stub = lambda n: (n[..., :3], n[..., 3])  # noqa: E731
    B, H, K = 4, 3, 2
    real = np.zeros((B, H + K, 4))
    real[:, H:, 0] = 0.02  # the cube moved 2 cm in x after the history
    real[:, H:, 3] = np.radians(10)
    truth = real[..., :3].copy()
    pred = real[:, H:].copy()
    pred[..., 1] += 0.01  # imagination 1 cm off in y
    pred[..., 3] += np.radians(3)
    acc = ev.StateDriftAccumulator(K)
    acc.add(stub, real, pred, H, truth)
    r = acc.result()
    assert np.allclose(r["pos_cm/model"], 1.0) and np.allclose(r["pos_self_cm/model"], 1.0)
    assert np.allclose(r["pos_cm/reader"], 0.0) and np.allclose(r["pos_cm/copy_last"], 2.0)
    assert np.allclose(r["pos_self_cm/copy_last"], 2.0)
    assert np.allclose(r["yaw_self_deg/model"], 3.0) and np.allclose(r["yaw_self_deg/copy_last"], 10.0)
    assert r["n_clips"] == B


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


def test_note_redundancy_counts_planted_copies():
    rng = np.random.default_rng(0)
    n = 3000
    base = rng.normal(size=(n, 10))
    copies = base[:, :3] * [2.0, -1.0, 0.5] + 1e-3 * rng.normal(size=(n, 3))  # near-exact copies of slots 0-2
    mix = (base[:, 3:5].sum(1) + 1e-3 * rng.normal(size=n))[:, None]  # a sum of two slots: R2 ~1, but no 0.9 pair
    z = np.hstack([base, copies, mix, np.zeros((n, 1))])  # + one constant slot
    episodes = np.repeat(np.arange(n // 30), 30)
    yaw = rng.uniform(-np.pi, np.pi, n)
    pos = np.column_stack([base[:, 5], base[:, 6], base[:, 7]]) * 0.05  # position lives in slots 5-7 only
    r = ev.note_redundancy(z, episodes, pos, yaw)
    k = "health/redundancy/"
    # copies and their originals (6) + the sum and its two parts (3) are predictable from the rest
    assert r[k + "slots_r2_gt_0.99"] == 9 and r[k + "slots_r2_gt_0.9"] == 9
    assert r[k + "pairs_corr_gt_0.9"] == 3 and r[k + "constant_slots"] == 1
    assert r[k + "pcs_99"] == 10  # 10 independent directions
    # every slot but 5, 6, 7 can go without changing the position reader
    assert r[k + "loo_pos_droppable"] == 14 - 3 and r[k + "reader_pos_r2"] > 0.99


def test_note_redundancy_block_inverse_matches_explicit_ridge():
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(1)
    Z = rng.normal(size=(500, 6)) @ rng.normal(size=(6, 6))
    Z = (Z - Z.mean(0)) / Z.std(0)
    lam = 3.0
    P = np.linalg.inv(Z.T @ Z + lam * np.eye(6))
    for j in range(6):
        others = [i for i in range(6) if i != j]
        w = Ridge(alpha=lam, fit_intercept=False).fit(Z[:, others], Z[:, j]).coef_
        assert np.allclose(-P[others, j] / P[j, j], w)


def test_planning_pose_success_needs_position_and_yaw():
    # 4 must_move episodes, 3 of them turn_needed. Pose success = position success AND yaw end <= d.
    facts = {"move_cm": np.array([1.0, 10, 10, 10, 10]), "goal_yaw_change_deg": np.array([0.0, 2, 20, 40, 30]),
             "final_yaw_err_deg": np.array([1.0, 1, 12, 25, 5]), "final_dist_cm": np.array([1.0, 3, 3, 9, 2])}
    s = summarize(np.array([1, 1, 1, 0, 1]), facts)
    assert s["plan/turn_needed/n"] == 3 and s["plan/turn_needed/success"] == pytest.approx(2 / 3)
    assert s["plan/turn_needed/success_pose10"] == pytest.approx(1 / 3)  # only the 5-degree one
    assert s["plan/turn_needed/success_pose15"] == pytest.approx(2 / 3)
    assert s["plan/turn_needed/success_pose30"] == pytest.approx(2 / 3)  # the 25-degree one failed on position
    assert s["plan/all/success_pose10"] == pytest.approx(3 / 5)
    assert s["plan/turn_needed/yaw_err_end_median"] == 12 and s["plan/turn_needed/yaw_err_start_median"] == 30
    assert s["plan/turn_needed/yaw_err_halved"] == pytest.approx(1 / 3)  # 20->12 no, 40->25 no, 30->5 yes
    assert s["plan/check/final_pos_matches_success"] == 1.0
    # Without the final pose (old results), only the position-only headline is produced.
    old = summarize(np.array([1, 1, 1, 0, 1]), {k: facts[k] for k in ("move_cm", "goal_yaw_change_deg")})
    assert not any("pose" in k or "yaw_err" in k for k in old)
    nan = summarize(np.array([1, 1, 1, 0, 1]), {**facts, "final_yaw_err_deg": np.full(5, np.nan)})
    assert not any("pose" in k for k in nan)


def test_summary_lists_planning_per_run_with_wilson_ci(tmp_path):
    lo, hi = eval_summary.wilson(0.5, 48)
    assert lo == pytest.approx(0.3637, abs=1e-3) and hi == pytest.approx(0.6363, abs=1e-3)
    write_metrics(tmp_path, "cube-sigreg-none-s0", "cube-sigreg-none", 0,
                  **{"plan/all/success": 0.66, "plan/all/n": 200, "plan/must_move/success": 0.456, "plan/must_move/n": 125,
                     "plan/turn_needed/success": 0.5, "plan/turn_needed/n": 48,
                     "plan/turn_needed/success_pose15": 0.25, "plan/turn_needed/yaw_err_end_median": 14.2,
                     "plan/turn_needed/yaw_err_start_median": 19.0, "plan/turn_needed/yaw_err_halved": 0.3})
    md = eval_summary.summarize(tmp_path)
    row = next(l for l in md.splitlines() if l.startswith("| cube-sigreg-none-s0 |"))
    assert "50 [36–64] (48)" in row and "14.2 / 19.0" in row and row.count("–") >= 2  # pose10/30 missing
    assert "| plan/turn_needed/success_pose15 | 25.0 (n=1) |" in md


def test_stream_blocks_reads_ranges_and_skips_the_rest():
    msgs = []
    b = ev.stream_blocks({"slow": {"enabled": True, "range": [-24, 0], "weight": 1.0}, "prog": [144, 168],
                          "off": {"enabled": False, "range": [0, 8]}, "nosize": {"enabled": True, "size": 24},
                          "se": {"start": 0, "end": 4}}, 192, log=msgs.append)
    assert list(b) == ["slow", "prog", "se"]
    assert b["slow"][0] == 168 and b["slow"][-1] == 191 and len(b["prog"]) == 24 and len(b["se"]) == 4
    assert any("nosize" in m for m in msgs)
    assert ev.stream_blocks(None, 192) == {}
    with pytest.raises(ValueError):
        ev.stream_blocks({"bad": [180, 200]}, 192)


def test_block_probes_find_the_block_that_holds_rotation():
    rng = np.random.default_rng(0)
    n, eps = 1200, np.repeat(np.arange(60), 20)
    yaw = rng.uniform(0, 2 * np.pi, n)
    pos = rng.normal(size=(n, 3))
    z = rng.normal(size=(n, 32))
    z[:, 28], z[:, 29] = np.cos(4 * yaw), np.sin(4 * yaw)  # rotation only in the block (last 4 dims)
    z[:, 0:3] = pos  # position only outside it
    obs = np.zeros((n, 19))
    t = ev.probe_targets(obs, pos, yaw)
    out = ev.block_probes(z, t, eps, {"slow": np.arange(28, 32)}, readers=("linear",))
    assert out["probe_block/slow/dims"] == 4 and out["probe_block/slow_rest/dims"] == 28
    assert out["probe_block/slow/cube_yaw_mean/linear"] > 0.95 and out["probe_block/slow_rest/cube_yaw_mean/linear"] < 0.1
    assert out["probe_block/slow_rest/cube_pos_mean/linear"] > 0.95 and out["probe_block/slow/cube_pos_mean/linear"] < 0.1
    assert out["probe_block/whole/cube_yaw_mean/linear"] > 0.95
    assert ev.block_probes(z, t, eps, {}) == {}


def test_summary_shows_derived_runs_next_to_their_source_and_checks_frozen_readers(tmp_path):
    from eval_summary import summarize

    def put(name, arm, seed, metrics):
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"name": name, "arm": arm, "seed": seed, "metrics": metrics}))

    base = {"probe/rotation_mean/linear": 0.6, "health/effective_rank": 76.0, "plan/all/success": 0.795,
            **{f"pdrift/k{k}/pos_self_cm/model": 0.3 * k for k in range(1, 11)}}
    put("cube-sigreg-idm-s2", "cube-sigreg-idm", 2, base)
    put("cube-sigreg-idm-s2-sleep", "cube-sigreg-idm-s2-sleep", None,
        {**base, "plan/all/success": 0.81, "pdrift/k10/pos_self_cm/model": 2.0})
    put("cube-sigreg-idm-s2-nap", "cube-sigreg-idm-s2-nap", None, {**base, "probe/rotation_mean/linear": 0.5})
    md = summarize(tmp_path)
    assert "## Runs derived from cube-sigreg-idm-s2" in md
    assert "idm + sleep (seed 2)" in md and "idm + nap (seed 2)" in md
    row = next(line for line in md.splitlines() if line.startswith("| pdrift/k10/pos_self_cm/model | 3.000"))
    assert "2.000" in row
    assert "cube-sigreg-idm-s2-sleep: all 2 reader and health values equal" in md
    assert "**CHECK FAILED** cube-sigreg-idm-s2-nap: 1 of 2" in md


def test_summary_shows_distractor_readers_as_lower_is_better(tmp_path):
    from eval_summary import summarize

    m = {f"probe/{t}/{r}": v for r in ("linear", "knn", "trees")
         for t, v in {"distractor_x": 0.2, "distractor_y": 0.4, "distractor_r": 0.1, "distractor_g": 0.1, "distractor_b": 0.4,
                      "cube_pos_x": 0.9, "cube_pos_y": 0.9, "cube_pos_z": 0.6}.items()}
    d = tmp_path / "cube-sigreg-none-dfixed-s0"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"name": d.name, "arm": "cube-sigreg-none-dfixed", "seed": 0, "metrics": m}))
    md = summarize(tmp_path)
    assert "| probe/distractor_xy_mean/linear (lower is better) | 0.300 (n=1) |" in md
    assert "| probe/distractor_rgb_mean/trees (lower is better) | 0.200 (n=1) |" in md
    assert "| probe/cube_pos_mean/linear | 0.800 (n=1) |" in md
    lines = md.splitlines()
    assert lines.index(next(l for l in lines if l.startswith("| probe/cube_pos_mean/linear"))) < \
        lines.index(next(l for l in lines if l.startswith("| probe/distractor_xy_mean/linear")))


def test_planning_painter_follows_the_episode_like_training_and_gives_the_goal_its_own_square():
    from jepa_research.cube_planning import GOAL_KEY, PlanningPainter
    from jepa_research.distractor import Distractor

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, size=(2, 3, 224, 224, 3), dtype=np.uint8)  # 2 envs, history 3
    goal = rng.integers(0, 255, size=(2, 3, 224, 224, 3), dtype=np.uint8)
    for mode in ("fixed", "drift", "flicker"):
        d = Distractor(mode, seed=7, region=(0, 0.85, 1, 1))
        p = PlanningPainter(d, episodes=[11, 42], starts=[3, 60], goal_offset=25)
        for t in range(4):
            out = p({"pixels": frames, "goal": goal, "other": 1})
            for i, (ep, s0) in enumerate(((11, 3), (42, 60))):
                steps = s0 + np.maximum(0, t - np.array([2, 1, 0]))
                want, _, _ = d.apply(frames[i], ep, steps)  # what training paints on those frames
                assert np.array_equal(out["pixels"][i], want), (mode, t, i)
                gwant, gxy, grgb = d.apply(goal[i][:1], GOAL_KEY + ep, [s0 + 25])
                assert np.array_equal(out["goal"][i][0], gwant[0])
                oxy, orgb = d.state(ep, [s0 + t])
                assert not np.allclose(gxy, oxy) and not np.allclose(grgb, orgb)  # independent goal square
            assert out["other"] == 1
        assert not np.array_equal(out["pixels"], frames)  # inputs are copies, never painted in place
        assert np.array_equal(frames, frames.copy())


def test_planning_painter_handles_frames_without_a_history_axis():
    from jepa_research.cube_planning import PlanningPainter
    from jepa_research.distractor import Distractor

    frames = np.zeros((2, 224, 224, 3), dtype=np.uint8)
    d = Distractor("drift", seed=1, region=(0, 0.85, 1, 1))
    p = PlanningPainter(d, episodes=[5, 6], starts=[0, 10], goal_offset=25)
    p({"pixels": frames})
    out = p({"pixels": frames})  # second call = one env step later
    want, _, _ = d.apply(frames[1][None], 6, [11])
    assert np.array_equal(out["pixels"][1], want[0])


def test_summary_lists_distractor_planning_next_to_clean(tmp_path):
    from eval_summary import summarize

    m = {}
    for p, v in (("plan/", 0.7), ("plan/distractor/", 0.5)):
        for s, n in (("all", 200), ("must_move", 125), ("turn_needed", 48)):
            m[f"{p}{s}/success"], m[f"{p}{s}/n"] = v, n
    d = tmp_path / "cube-sigreg-none-ddrift-s0"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"name": d.name, "arm": "cube-sigreg-none-ddrift", "seed": 0, "metrics": m,
                                                  "plan_seeding": {"seeding": "episode"}}))
    md = summarize(tmp_path)
    assert "| cube-sigreg-none-ddrift-s0 | 70 [" in md
    assert "| cube-sigreg-none-ddrift-s0 + distractor | 50 [" in md
    assert "| plan/distractor/all/success | 50.0 (n=1) |" in md


def test_reach_tracker_records_closest_approach_and_first_contact():
    from jepa_research.cube_planning import ReachTracker

    cube = np.array([[0.5, 0.0, 0.02], [0.4, 0.1, 0.02]])
    tr = ReachTracker(2, {"proprio_effector_pos": np.array([[0.5, 0.1, 0.02], [0.4, 0.3, 0.02]]),
                          "privileged_block_0_pos": cube, "proprio_gripper_contact": np.zeros((2, 1))})
    for t, (ee, contact) in enumerate([([[0.5, 0.1, 0.02], [0.4, 0.3, 0.02]], [0, 0]),
                                       ([[0.5, 0.02, 0.02], [0.4, 0.2, 0.02]], [1, 0]),
                                       ([[0.5, 0.05, 0.02], [0.4, 0.2, 0.02]], [1, 0])]):
        tr({"proprio_effector_pos": np.array(ee)[:, None], "privileged_block_0_pos": cube[:, None],
            "proprio_gripper_contact": np.array(contact, float)[:, None, None]})
    assert np.allclose(tr.min_cm, [2.0, 10.0])
    assert tr.first_contact.tolist() == [1, -1]


def test_reach_tracker_reads_the_env_info_key_names():
    from jepa_research.cube_planning import ReachTracker

    far = {"proprio_effector_pos": np.array([[0.5, 0.3, 0.02]]), "privileged_block_0_pos": np.array([[0.5, 0.0, 0.02]]),
           "proprio_gripper_contact": np.zeros((1, 1))}
    tr = ReachTracker(1, far)
    info = {"proprio/effector_pos": np.array([[[0.5, 0.03, 0.02]]]), "privileged/block_0_pos": np.array([[[0.5, 0.0, 0.02]]]),
            "proprio/gripper_contact": np.array([[[1.0]]])}
    tr(info)
    assert np.allclose(tr.min_cm, [30.0])  # step 0 is the dataset row
    tr(info)
    assert np.allclose(tr.min_cm, [3.0]) and tr.first_contact.tolist() == [1]


def test_reach_tracker_takes_step_0_from_the_recorded_start_not_the_reset():
    """At step 0 the env's info still describes the random reset. Env 0: the reset touches the cube, the recorded
    start does not. Env 1: the reverse."""
    from jepa_research.cube_planning import ReachTracker

    cube = np.array([[0.5, 0.0, 0.02]] * 2)

    def ee(*cm):
        return cube + np.array([[0.0, c / 100, 0.0] for c in cm])

    def info(cm, contact, cube_pos=cube):
        return {"proprio/effector_pos": ee(*cm)[:, None], "privileged/block_0_pos": cube_pos[:, None],
                "proprio/gripper_contact": np.array(contact, float)[:, None, None]}

    start = {"proprio_effector_pos": ee(12, 1), "privileged_block_0_pos": cube,
             "proprio_gripper_contact": np.array([[0.0], [0.9]])}
    tr = ReachTracker(2, start)
    tr(info([0, 30], [1, 0]))  # the reset
    assert tr.first_contact.tolist() == [-1, 0] and np.allclose(tr.min_cm, [12, 1])
    tr(info([8, 5], [0, 1]))  # from step 1 on the info is the real state
    tr(info([2, 6], [1, 0]))
    assert tr.first_contact.tolist() == [2, 0] and np.allclose(tr.min_cm, [2, 1])
    with pytest.raises(KeyError, match="proprio_gripper_contact"):  # no silent way back to the stale values
        ReachTracker(2, {k: v for k, v in start.items() if "contact" not in k})


def test_plan_audit_scores_expert_vs_cem_and_executed_gap():
    """Fake model whose dream after block j is the j-th block of actions and whose note of a frame is
    the frame itself; dataset frames r+5j equal the expert's block j, so the expert's dream is exact."""
    import torch
    from jepa_research.cube_planning import PlanAudit, summarize_audit

    D, n, H, B = 25, 2, 5, 5

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def get_cost(self, infos, cand):  # cand (1, 3, H, D)
            pred = torch.zeros(1, 3, H + 1, D)
            pred[:, :, 1:] = cand
            infos["predicted_emb"] = pred
            return pred[:, :, -1].pow(2).sum(-1)

        def encode(self, info):
            px = info["pixels"].float()
            info["emb"] = px.reshape(*px.shape[:2], -1)[..., :D]
            return info

    rows = np.array([100, 300])
    frame = lambda r: np.full(D, float(r % 7))  # recorded frame r's note

    class Dataset:
        def get_row_data(self, idx):
            idx = np.asarray(idx)
            # action at row r: frame(r') for the block r belongs to, so a block of 5 actions,
            # flattened time-major, is not needed exactly; build blocks directly below instead
            return {"action": np.stack([self.act.get(int(i), np.zeros(D // B)) for i in idx]), "pixels": np.stack([frame(int(i)) for i in idx])}

    ds = Dataset()
    ds.act = {}
    for r in rows:
        for j in range(1, H + 1):  # block j (actions r+5(j-1) .. r+5j-1) flattened = frame(r + 5j)
            blk = frame(r + B * j).reshape(B, D // B)
            for k in range(B):
                ds.act[int(r + B * (j - 1) + k)] = blk[k]

    class Ident:
        def transform(self, x):
            return x

    class Solver:
        device, dtype = "cpu", torch.float32

        def solve(self, info_dict, init_action=None):
            return {"actions": torch.ones(len(info_dict["pixels"]), H, D)}

    class Policy:
        def _prepare_info(self, d):
            return {k: torch.as_tensor(v) for k, v in d.items()}

    a = PlanAudit(Model(), ds, rows, {"action": Ident()}, horizon=H, block=B)
    pol, sol = Policy(), a.wrap_solver(Solver())
    sol.solve({"pixels": torch.zeros(n, 1, D)})
    for t in range(H * B + 1):
        real = np.stack([np.ones(D), np.zeros(D)])[:, None]  # env 0 really reaches the dreamed note, env 1 does not
        a.on_step(pol, {"pixels": real})
    a.finish()
    r = a.result()
    assert np.allclose(r["cost_cem"], D) and np.allclose(r["cost_zero"], 0)
    assert np.allclose(r["cost_expert"], [frame(r_ + 25).dot(frame(r_ + 25)) for r_ in rows])
    assert np.allclose(r["gap_k5"], [0.0, D])
    assert np.allclose(np.stack([r[f"expert_err_k{j}"] for j in range(1, 6)]), 0)  # expert dream is exact
    s = summarize_audit({**r, "expert_err_k1": np.ones(2), "success": np.array([True, False])})
    assert s["plan/audit/n"] == 2 and s["plan/audit/gap_k5_n_failure"] == 1
    assert s["plan/audit/gap_k1_over_onestep_failure"] == D and s["plan/audit/gap_k1_over_onestep_success"] == 0


def test_audit_refuses_distractor_planning():
    from jepa_research.cube_planning import run_planning

    with pytest.raises(ValueError, match="clean planning"):
        run_planning("x", 1, 0, 1, "/nonexistent", distractor=object(), audit=True)


def test_summary_shows_a_consolidated_run_beside_its_source_with_its_readers(tmp_path):
    """I19: <run>-cons averages the encoder too, so its readers differ by design: shown, not flagged."""
    from eval_summary import summarize

    def put(name, arm, seed, metrics):
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"name": name, "arm": arm, "seed": seed, "metrics": metrics}))

    base = {"probe/rotation_mean/linear": 0.6, "health/effective_rank": 76.0, "plan/all/success": 0.795,
            "pdrift/k10/pos_self_cm/model": 2.4}
    put("cube-sigreg-idm-s0", "cube-sigreg-idm", 0, base)
    put("cube-sigreg-idm-s0-cons", "cube-sigreg-idm-s0-cons", None,
        {**base, "probe/rotation_mean/linear": 0.65, "pdrift/k10/pos_self_cm/model": 2.0})
    put("cube-sigreg-idm-s0-conspred", "cube-sigreg-idm-s0-conspred", None, base)
    md = summarize(tmp_path)
    assert "slow average (all) (seed 0)" in md and "slow average (predictor) (seed 0)" in md
    assert next(l for l in md.splitlines() if l.startswith("| probe/rotation_mean/linear | 0.600 | 0.650"))
    assert "cube-sigreg-idm-s0-cons: encoder averaged too" in md and "CHECK FAILED" not in md
    assert "cube-sigreg-idm-s0-conspred: all 2 reader and health values equal" in md


def test_action_stats_fit_excludes_episodes_and_flags_unusual_blocks():
    from jepa_research.action_prior import action_blocks, fit_action_stats

    rng = np.random.default_rng(0)
    eps = np.repeat(np.arange(60), 50)
    acts = rng.normal(size=(len(eps), 5))
    acts[49::50] = np.nan  # last action of each episode, as in the recording
    b, be = action_blocks(acts, eps, 5)
    assert b.shape[1] == 25 and len(b) == 60 * 9  # the 10th block of each episode has the NaN
    st = fit_action_stats(acts, eps, exclude=[3, 7])
    assert not np.isin([3, 7], st.fit_episodes).any() and len(st.fit_episodes) == 58
    typical = st.mahalanobis(b[:100])
    assert 3.5 < np.median(typical) < 6.5  # about sqrt(25)
    assert st.mahalanobis(np.full(25, 4.0)) > st.q99  # a block the robot never did


def test_episode_seeding_makes_each_episodes_samples_independent_of_its_batch():
    import torch
    from jepa_research.cube_planning import EpisodeSeeding

    class Solver:  # draws each env's "plan" from one shared generator, envs in order (like CEMSolver)
        batch_size = 1

        def __init__(self):
            self.torch_gen = torch.Generator().manual_seed(1234)

        def solve(self, info_dict, init_action=None):
            n = len(info_dict["step_idx"])
            a = torch.stack([torch.randn(5, 25, generator=self.torch_gen) for _ in range(n)])
            return {"costs": [0.0] * n, "actions": a, "mean": [a], "var": [a.abs()]}

    def info(eps):
        e = torch.tensor(eps)[:, None]
        return {"goal_ep_idx": e, "goal_step_idx": e * 10 + 25, "step_idx": torch.zeros_like(e)}

    plain_a = Solver().solve(info([2, 3]))["actions"][0]
    plain_b = Solver().solve(info([7, 2]))["actions"][1]
    assert not torch.equal(plain_a, plain_b)  # LeWM's: episode 2's samples depend on its batch

    s1, s2 = Solver(), Solver()
    EpisodeSeeding(42).wrap(s1), EpisodeSeeding(42).wrap(s2)
    ep2_in_a = s1.solve(info([1, 2, 3]))["actions"][1]
    ep2_in_b = s2.solve(info([7, 2]))["actions"][1]
    assert torch.equal(ep2_in_a, ep2_in_b)
    s3 = Solver()
    EpisodeSeeding(43).wrap(s3)
    assert not torch.equal(s3.solve(info([2]))["actions"][0], ep2_in_a)  # another cem_seed = another replay


def test_oracle_init_feeds_expert_plan_once():
    import numpy as np
    import torch

    from jepa_research.cube_planning import OracleInit

    seen = []

    class Solver:
        def solve(self, info, init_action=None):
            seen.append(None if init_action is None else init_action.clone())
            return init_action

    plan = np.arange(2 * 5 * 25, dtype=np.float32).reshape(2, 5, 25)
    s = OracleInit(plan).wrap(Solver())
    s.solve({"pixels": torch.zeros(1, 3)})          # subset of envs: not the batch's first solve, untouched
    s.solve({"pixels": torch.zeros(2, 3)})          # first full solve: the expert's plan
    s.solve({"pixels": torch.zeros(2, 3)}, torch.ones(2, 5, 25))  # later solves keep the planner's own
    assert seen[0] is None
    assert torch.equal(seen[1], torch.from_numpy(plan))
    assert torch.equal(seen[2], torch.ones(2, 5, 25))


def test_read_rows_restores_order():
    import numpy as np

    from jepa_research.cube_planning import read_rows

    class DS:
        def get_row_data(self, idx):
            idx = np.asarray(idx)
            assert (np.diff(idx) > 0).all(), "h5-style: strictly increasing rows only"
            return {"x": idx * 10, "y": np.stack([idx, -idx], 1), "name": "cube"}

    got = read_rows(DS(), [5, 1, 9, 3, 5])  # repeats too: overlapping 25-row windows of nearby start rows
    assert got["x"].tolist() == [50, 10, 90, 30, 50]
    assert got["y"][:, 1].tolist() == [-5, -1, -9, -3, -5]
    assert got["name"] == "cube"


def test_subset_result_slices_per_episode_arrays_only():
    import numpy as np

    from jepa_research.cube_planning import subset_result

    res = {"success": np.array([1, 0, 1, 1]), "position": np.arange(4), "seconds": 12.0,
           "gap_k1": np.array([1.0, 2.0, 3.0, 4.0])}
    s = subset_result(res, res["position"] < 2)
    assert s["success"].tolist() == [1, 0] and s["gap_k1"].tolist() == [1.0, 2.0] and s["seconds"] == 12.0


def test_rescore_merge_keeps_legacy_once(tmp_path):
    import json

    from rescore_merge import merge

    run, new = tmp_path / "run", tmp_path / "new"
    run.mkdir(), new.mkdir()
    (run / "metrics.json").write_text(json.dumps({"metrics": {"plan/all/success": 0.7, "plan/distractor/all/success": 0.5,
                                                              "probe/x": 1.0}, "seconds": {"planning": 9}}))
    (run / "planning_episodes.csv").write_text("old")
    (new / "metrics.json").write_text(json.dumps({"metrics": {"plan/all/success": 0.8, "plan/all/n": 600},
                                                  "plan_seeding": {"seeding": "episode"}, "seconds": {"planning": 30}}))
    (new / "planning_episodes.csv").write_text("new")
    m = merge(run, new)["metrics"]
    assert m["plan/all/success"] == 0.8 and m["plan_legacy/all/success"] == 0.7
    assert "plan/distractor/all/success" not in m and m["plan_legacy/distractor/all/success"] == 0.5
    assert m["probe/x"] == 1.0
    assert (run / "planning_episodes.csv").read_text() == "new"
    assert (run / "planning_episodes_legacy.csv").read_text() == "old"
    (new / "metrics.json").write_text(json.dumps({"metrics": {"plan/all/success": 0.9, "plan/all/n": 600},
                                                  "plan_seeding": {"seeding": "episode"}}))
    m = merge(run, new)["metrics"]  # a second rescore never overwrites the legacy numbers
    assert m["plan/all/success"] == 0.9 and m["plan_legacy/all/success"] == 0.7
    assert (run / "planning_episodes_legacy.csv").read_text() == "old"


def test_plan_audit_end_costs_map_the_second_solve_to_running_envs():
    import torch
    from jepa_research.cube_planning import PlanAudit

    D, H, B = 4, 5, 5

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def get_cost(self, infos, cand):  # (1, S, H, D): cost = the plan's last block, squared
            return cand[:, :, -1].pow(2).sum(-1)

        def encode(self, info):
            px = info["pixels"].float()
            info["emb"] = px.reshape(*px.shape[:2], -1)[..., :D]
            return info

    class Solver:
        device, dtype = "cpu", torch.float32

        def solve(self, info_dict, init_action=None):
            m = len(info_dict["pixels"])
            return {"actions": torch.arange(1, m + 1, dtype=torch.float32)[:, None, None].expand(m, H, D).clone()}

    class Policy:
        def _prepare_info(self, d):
            return {k: torch.as_tensor(v) for k, v in d.items()}

    a = PlanAudit(Model(), None, np.array([0, 10, 20]), {}, horizon=H, block=B)
    sol = a.wrap_solver(Solver())
    a.scored = True  # skip the first-solve scoring (needs the dataset); this test is about the end audit
    sol.solve({"pixels": torch.zeros(3, 1, D)})
    for t in range(H * B + 1):
        term = np.array([False, t >= 10, False])  # env 1 succeeded early
        a.on_step(Policy(), {"pixels": np.zeros((3, 1, D)), "terminated": term})
        if t == H * B:
            sol.solve({"pixels": torch.zeros(2, 1, D)})  # the second solve: envs 0 and 2 only
    assert a.replan_idx.tolist() == [0, 2]
    assert np.allclose(a.pred_end_cost, [D * 1.0, np.nan, D * 4.0], equal_nan=True)
    a.goal_note = torch.zeros(3, D)
    a.finish_end({"pixels": np.stack([np.ones((1, D)), np.zeros((1, D)), 2 * np.ones((1, D))]), "other": 1})
    assert np.allclose(a.real_end_cost, [D, 0, 4 * D])


def test_end_split_classifies_failures_against_the_successes_yardstick():
    from jepa_research.cube_planning import end_split

    succ = np.array([1] * 10 + [0] * 4, bool)
    real = np.r_[np.linspace(0.1, 1.0, 10), [0.5, 5.0, 5.0, 5.0]]
    pred = np.r_[np.full(10, 0.3), [0.2, 0.4, 7.0, np.nan]]
    out = end_split({"success": succ, "real_end_cost": real, "pred_end_cost": pred})
    assert out["plan/audit/end/failures"] == 4
    assert (out["plan/audit/end/aliasing"], out["plan/audit/end/dream_wrong"], out["plan/audit/end/both_far"],
            out["plan/audit/end/unscored"]) == (1, 1, 1, 1)
    sub = end_split({"success": succ, "real_end_cost": real, "pred_end_cost": pred},
                    mask=np.r_[np.ones(10, bool), [True, False, False, False]], prefix="x/")
    assert sub["x/failures"] == 1 and sub["x/aliasing"] == 1 and sub["x/yardstick"] == out["plan/audit/end/yardstick"]


def test_expert_action_plan_handles_start_rows_closer_than_a_plan():
    from jepa_research.cube_planning import expert_action_plan

    class DS:
        def get_row_data(self, idx):
            idx = np.asarray(idx)
            assert (np.diff(idx) > 0).all(), "h5-style: strictly increasing rows only"
            return {"action": np.stack([idx, idx], 1).astype(float)}

    class Ident:
        def transform(self, x):
            return x

    plan = expert_action_plan(DS(), [100, 110], {"action": Ident()}, horizon=5, block=5)  # windows overlap
    assert plan.shape == (2, 5, 10)
    assert plan[1].reshape(-1, 2)[0].tolist() == [110, 110] and plan[0].reshape(-1, 2)[-1].tolist() == [124, 124]


def test_weighted_criterion_matches_lewm_and_masks_dims():
    import torch
    import torch.nn.functional as F

    from jepa_research.cube_planning import cost_weights, weighted_criterion

    class M:
        def criterion(self, info_dict):  # LeWM's JEPA.criterion
            pred, goal = info_dict["predicted_emb"], info_dict["goal_emb"]
            goal = goal[..., -1:, :].expand_as(pred)
            return F.mse_loss(pred[..., -1:, :], goal[..., -1:, :], reduction="none").sum(dim=tuple(range(2, pred.ndim)))

    torch.manual_seed(0)
    info = {"predicted_emb": torch.randn(2, 3, 4, 8), "goal_emb": torch.randn(2, 3, 1, 8)}
    plain, m = M().criterion(info), M()
    weighted_criterion(m, np.ones(8))
    assert torch.allclose(m.criterion(info), plain)
    d2 = (info["predicted_emb"][..., -1, :] - info["goal_emb"][..., -1, :]) ** 2
    weighted_criterion(m, cost_weights(8, "mask:2:5"))
    assert torch.allclose(m.criterion(info), d2.sum(-1) - d2[..., 2:5].sum(-1))
    weighted_criterion(m, cost_weights(8, "only:2:5"))
    assert torch.allclose(m.criterion(info), d2[..., 2:5].sum(-1))
    weighted_criterion(m, cost_weights(8, "scale:2:5:4"))
    assert torch.allclose(m.criterion(info), d2.sum(-1) + 3 * d2[..., 2:5].sum(-1))
    with pytest.raises(ValueError):
        cost_weights(8, "mask:5:2")
    with pytest.raises(ValueError):
        cost_weights(8, "scale:2:5:-1")
    with pytest.raises(ValueError):
        weighted_criterion(m, np.ones(7)) or m.criterion(info)


def test_summary_marks_planning_scores_from_before_per_episode_seeds(tmp_path):
    def run(name, arm, seed, **extra):
        d = tmp_path / name
        d.mkdir()
        m = {"plan/all/success": 0.8, "plan/all/n": 200, "drift/k10/model": 0.1}
        (d / "metrics.json").write_text(json.dumps({"name": name, "arm": arm, "seed": seed, "metrics": m, **extra}))

    new = {"plan_seeding": {"seeding": "episode"}}
    run("a-s0", "a", 0, **new)
    run("a-s1", "a", 1)  # old: no plan_seeding recorded
    run("b-s0", "b", 0, **new)
    lines = eval_summary.summarize(tmp_path).splitlines()
    plan = next(x for x in lines if x.startswith("| plan/all/success |"))
    _, _, a, b, _ = plan.split("|")
    assert "†" in a and "†" not in b  # one old seed marks the whole mean
    assert "†" not in next(x for x in lines if x.startswith("| drift/k10/model |"))  # drift does not use the planner
    assert any(x.startswith("| a-s1 † |") for x in lines) and any(x.startswith("| a-s0 |") for x in lines)
    assert lines.count(eval_summary.OLD_SEED_NOTE) == 2
