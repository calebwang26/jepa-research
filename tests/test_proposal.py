"""I21 proposal head: shapes, the train/validation guard, ProposalInit's modes and its batch independence under
episode seeding, the held-out start-row sampler, refusals, and the paired sign test. Fakes only (no GPU, no
real recording; one tiny h5 written to tmp)."""

from __future__ import annotations

import importlib.util
import json

import h5py
import hdf5plugin
import numpy as np
import pytest
import torch

from jepa_research.cube_planning import EpisodeSeeding, expert_action_plan, run_planning, sample_start_rows
from jepa_research.lewm import REPO_ROOT
from jepa_research.proposal import (ProposalHead, ProposalInit, build_pairs, check_fingerprint, check_proposal_fits,
                                    choose_episodes, expert_targets, fit_head, load_proposal, paired, pair_starts,
                                    planner_notes, regression_report, sign_test, train_proposal)

D, H, A = 8, 5, 25  # note size, horizon, block * action_dim


class NoteModel(torch.nn.Module):
    """Note of a frame = its first D numbers (scaled), whatever the batch."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.p = torch.nn.Parameter(torch.tensor(float(scale)))

    def encode(self, info):
        px = info["pixels"].float()
        info["emb"] = self.p * px.reshape(*px.shape[:2], -1)[..., :D]
        return info

    def get_cost(self, info_dict, candidates):
        """LeWM's call shape: info values (envs, candidates, ...), candidates (envs, S, horizon, D) -> (envs, S).
        Cost = plan size + the env's first pixel, so a wrong env slice shows."""
        b, s = candidates.shape[:2]
        assert info_dict["pixels"].shape[:2] == (b, s) and info_dict["goal"].shape[:2] == (b, s)
        return candidates.pow(2).sum((-2, -1)) + info_dict["pixels"].reshape(b, s, -1)[..., 0]


def head(seed=0):
    torch.manual_seed(seed)
    return ProposalHead(D, H, A, hidden=16, depth=2).eval()


def info(eps, steps=None):
    e = torch.tensor(eps)[:, None]
    s = e * 10 + 25 if steps is None else torch.tensor(steps)[:, None]
    px = torch.stack([torch.full((1, D), float(x)) + torch.arange(D) * 0.1 for x in eps])  # (n, 1, D)
    return {"pixels": px, "goal": -px, "goal_ep_idx": e, "goal_step_idx": s, "step_idx": torch.zeros_like(e)}


# ----------------------------------------------------------------------------- head and data


def test_head_shapes_and_note_size_check():
    h = head()
    assert h(torch.zeros(3, D), torch.zeros(3, D)).shape == (3, H, A)
    assert h(torch.zeros(D), torch.zeros(D)).shape == (H, A)
    with pytest.raises(ValueError, match="notes must be"):
        h(torch.zeros(3, D + 1), torch.zeros(3, D + 1))


def test_expert_targets_match_the_planners_expert_plan():
    rng = np.random.default_rng(0)
    acts = rng.normal(size=(200, 5)).astype(np.float32)
    mean, scale = acts.mean(0).astype(np.float64), acts.std(0).astype(np.float64)

    class DS:
        def get_row_data(self, idx):
            return {"action": acts[np.asarray(idx)]}

    class Scaler:
        def transform(self, a):
            return (a - mean) / scale

    rows = np.array([3, 40, 120])
    ref = expert_action_plan(DS(), rows, {"action": Scaler()}, 5, 5)
    got = expert_targets(acts, rows, mean, scale, 5, 5)
    assert got.shape == (3, 5, 25) and np.allclose(got, ref, atol=1e-5)
    assert np.allclose(got[1, 2, 5:10], (acts[40 + 11] - mean) / scale, atol=1e-5)  # block 2, step 1: time-major


def test_pairs_follow_the_planners_rule_and_skip_missing_actions():
    assert pair_starts(60, 5, 25, 25).tolist() == list(range(0, 35, 5))  # step <= 60 - 25 - 1 and room for 25 actions
    ep_len, ep_off = np.array([60, 60, 25]), np.array([0, 60, 120])
    acts = np.random.default_rng(0).normal(size=(150, 5))
    acts[ep_off + ep_len - 1] = np.nan
    rows = np.concatenate([ep_off[e] + np.arange(0, ep_len[e], 5) for e in range(3)])
    z = rows[:, None].astype(np.float32) * np.ones((1, D), np.float32)  # note of row r = r
    p = build_pairs(z, rows, ep_len, ep_off, [0, 1, 2], acts, np.zeros(5), np.ones(5), stride=5, goal_offset=25,
                    horizon=5, block=5)
    assert np.isfinite(p["target"]).all() and set(p["episode"].tolist()) == {0, 1}  # episode 2 too short
    assert np.allclose(p["goal"][:, 0] - p["cur"][:, 0], 25) and np.allclose(p["cur"][:, 0], p["row"])
    with pytest.raises(ValueError, match="multiple of the frame stride"):
        build_pairs(z, rows, ep_len, ep_off, [0], acts, np.zeros(5), np.ones(5), stride=4, goal_offset=25,
                    horizon=5, block=5)
    eps = choose_episodes(np.full(100, 60), np.arange(100), 5, 25, 25, max_pairs=20, seed=0)
    assert len(eps) == 3 and (np.diff(eps) > 0).all()  # 7 pairs per episode: 3 episodes reach 20


def test_fit_head_beats_the_mean_on_new_inputs():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2 * D, H * A)) * 0.3
    def make(n):
        c, g = rng.normal(size=(n, D)), rng.normal(size=(n, D))
        return c, g, (np.concatenate([c, g], 1) @ w).reshape(n, H, A).astype(np.float32)
    c, g, t = make(2000)
    h = fit_head(c, g, t, hidden=64, depth=2, epochs=40, batch=256, lr=3e-3, log=lambda s: None)
    c2, g2, t2 = make(500)
    r = regression_report(h, c2, g2, t2, t.mean(0))
    assert r["n"] == 500 and r["mse"] < 0.2 * r["mse_mean_baseline"] and r["r2_vs_mean"] > 0.8


# ----------------------------------------------------------------------------- training on a recording


def tiny_h5(path, n_eps=8, ep_len=60, hw=16, seed=0):
    rng = np.random.default_rng(seed)
    n = n_eps * ep_len
    off = np.arange(n_eps) * ep_len
    act = rng.normal(size=(n, 5)).astype(np.float32)
    act[off + ep_len - 1] = np.nan
    with h5py.File(path, "w") as f:
        f.create_dataset("pixels", data=rng.integers(0, 256, (n, hw, hw, 3), dtype=np.uint8),
                         chunks=(1, hw, hw, 3), **hdf5plugin.Blosc(cname="lz4", clevel=5))
        f.create_dataset("action", data=act)
        f.create_dataset("ep_len", data=np.full(n_eps, ep_len, dtype=np.int32))
        f.create_dataset("ep_offset", data=off.astype(np.int64))
        f.create_dataset("ep_idx", data=np.repeat(np.arange(n_eps), ep_len))
        f.create_dataset("step_idx", data=np.tile(np.arange(ep_len), n_eps))
    return path


def test_train_proposal_refuses_validation_episodes_in_training(tmp_path):
    h5 = tiny_h5(tmp_path / "rec.h5")
    kw = dict(run_name="x", checkpoint="x.pt", img_size=16, device="cpu", log=lambda s: None)
    with pytest.raises(ValueError, match="validation episodes are in the training set"):
        train_proposal(NoteModel(), h5, [1, 4], tmp_path / "out", train_episodes=[0, 1, 2], **kw)
    with pytest.raises(ValueError, match="no validation episodes"):
        train_proposal(NoteModel(), h5, [], tmp_path / "out", **kw)
    with pytest.raises(ValueError, match="not in the recording"):
        train_proposal(NoteModel(), h5, [99], tmp_path / "out", **kw)


def test_train_proposal_on_a_tiny_recording_holds_out_validation_and_round_trips(tmp_path):
    h5 = tiny_h5(tmp_path / "rec.h5")
    h, meta = train_proposal(NoteModel(), h5, [1, 4], tmp_path / "out", run_name="cube-x-s0", checkpoint="w.pt",
                             img_size=16, hidden=16, depth=2, epochs=2, max_pairs=None, val_pairs=None,
                             device="cpu", log=lambda s: None)
    saved = json.loads((tmp_path / "out" / "proposal_head.json").read_text())
    assert saved["excluded_episodes"] == [1, 4] and saved["excluded_episodes_n"] == 2
    assert saved["train_episodes_n"] == 6 and saved["train_pairs"] == 6 * 7
    assert saved["regression"]["heldout"]["n"] == 2 * 7 and "mse_mean_baseline" in saved["regression"]["heldout"]
    assert len(saved["action_mean"]) == 5 and saved["horizon"] == 5 and saved["goal_offset"] == 25
    h2 = load_proposal(tmp_path / "out" / "proposal_head.pt")
    x = torch.randn(2, D)
    assert torch.equal(h(x, x), h2(x, x)) and h2.meta["run_name"] == "cube-x-s0"
    check_fingerprint(h2.meta, NoteModel())  # same encoder: accepted
    with pytest.raises(ValueError, match="another model's notes"):
        check_fingerprint(h2.meta, NoteModel(scale=2.0))


def test_check_proposal_fits_refuses_mismatches():
    meta = {"horizon": 5, "block": 5, "goal_offset": 25, "action_mean": [0.0] * 5, "action_scale": [1.0] * 5,
            "excluded_episodes": [3, 5, 9]}
    ok = dict(horizon=5, block=5, goal_offset=25, action_mean=np.zeros(5), action_scale=np.ones(5), start_episodes=[3, 9])
    check_proposal_fits(meta, **ok)
    for change, msg in ((dict(horizon=4), "horizon"), (dict(goal_offset=20), "goal_offset"),
                        (dict(action_scale=np.full(5, 2.0)), "normalisation"), (dict(start_episodes=None), "held-out"),
                        (dict(start_episodes=[3, 4]), "not held out")):
        with pytest.raises(ValueError, match=msg):
            check_proposal_fits(meta, **{**ok, **change})


# ----------------------------------------------------------------------------- planner side


class RecordingSolver:
    dtype = torch.float32
    batch_size = 1

    def __init__(self):
        self.seen = []
        self.torch_gen = torch.Generator().manual_seed(1234)

    def solve(self, info_dict, init_action=None):
        self.seen.append(None if init_action is None else init_action.clone())
        n = len(info_dict["pixels"])
        mean = torch.zeros(n, H, A) if init_action is None else init_action
        a = mean + torch.stack([torch.randn(H, A, generator=self.torch_gen) for _ in range(n)])
        return {"costs": [0.0] * n, "actions": a, "mean": [a], "var": [a.abs()]}


def test_proposal_init_starts_every_solve_from_each_envs_own_plan():
    h, m = head(), NoteModel()
    s = ProposalInit(h, m, "init").wrap(RecordingSolver())
    x = info([1, 2, 3])
    s.solve(x)
    s.solve(info([2]), torch.ones(1, 2, A))  # a later solve (warm start given): replaced by the head's plan too
    cur, goal = planner_notes(m, x)
    assert torch.allclose(s.seen[0], h(cur, goal), atol=1e-6) and s.seen[0].shape == (3, H, A)
    assert torch.allclose(s.seen[1], h(cur[1:2], goal[1:2]), atol=1e-6)
    assert torch.allclose(cur[1], torch.full((D,), 2.0) + torch.arange(D) * 0.1) and torch.allclose(goal, -cur)


def test_proposal_only_executes_the_plan_without_search():
    h, m = head(), NoteModel()
    base = RecordingSolver()
    s = ProposalInit(h, m, "only").wrap(base)
    x = info([1, 2])
    out = s.solve(x)
    assert base.seen == []  # CEM never ran
    assert torch.allclose(out["actions"], h(*planner_notes(m, x)), atol=1e-6) and out["actions"].shape == (2, H, A)


def test_proposal_shuffled_uses_another_episodes_notes():
    h, m = head(), NoteModel()
    pi = ProposalInit(h, m, "shuffled")
    s = pi.wrap(RecordingSolver())
    x = info([1, 2, 3, 4])
    s.solve(x)
    own = h(*planner_notes(m, x))
    got = s.seen[0]
    for i in range(4):
        assert not torch.allclose(got[i], own[i])
        j = [k for k in range(4) if torch.allclose(got[i], own[k], atol=1e-6)]
        assert len(j) == 1 and j[0] != i  # exactly another env's plan
    # a later solve with one env still uses its fixed partner (from the cache), no error
    later = info([3])
    s.solve(later)
    p = pi.partner[(3, 55)]
    assert p != (3, 55) and torch.allclose(s.seen[1][0], own[[1, 2, 3, 4].index(p[0])], atol=1e-6)
    with pytest.raises(ValueError, match="at least 2 envs"):
        ProposalInit(h, m, "shuffled").wrap(RecordingSolver()).solve(info([1]))
    with pytest.raises(ValueError, match="proposal_mode must be"):
        ProposalInit(h, m, "warm")


def test_proposal_shuffled_goal_keeps_own_current_note_and_takes_the_partners_goal():
    h, m = head(), NoteModel()
    pi = ProposalInit(h, m, "shuffled_goal")
    s = pi.wrap(RecordingSolver())
    eps = [1, 2, 3, 4]
    x = info(eps)
    s.solve(x)
    cur, goal = planner_notes(m, x)
    shuf = ProposalInit(h, m, "shuffled")
    shuf.wrap(RecordingSolver()).solve(x)
    assert shuf.partner == pi.partner  # same partner rule as 'shuffled'
    for i, e in enumerate(eps):
        p = eps.index(pi.partner[(e, e * 10 + 25)][0])
        assert p != i
        assert torch.allclose(s.seen[0][i], h(cur[i:i + 1], goal[p:p + 1])[0], atol=1e-6)
        assert not torch.allclose(s.seen[0][i], h(cur[p:p + 1], goal[p:p + 1])[0])  # not the partner's plan
    # a later single-env solve: own (fresh) current note, the partner's goal from the cache
    later = info([3])
    later["pixels"] = later["pixels"] + 0.5  # the env has moved
    s.solve(later)
    c3, _ = planner_notes(m, later)
    p = eps.index(pi.partner[(3, 55)][0])
    assert torch.allclose(s.seen[1][0], h(c3, goal[p:p + 1])[0], atol=1e-6)
    with pytest.raises(ValueError, match="at least 2 envs"):
        ProposalInit(h, m, "shuffled_goal").wrap(RecordingSolver()).solve(info([1]))


def test_proposal_with_episode_seeding_is_independent_of_the_batch():
    h, m = head(), NoteModel()

    def solver(seed=42, prop=True):
        s = EpisodeSeeding(seed).wrap(RecordingSolver())  # inner, as in make_policy
        return ProposalInit(h, m, "init").wrap(s) if prop else s

    ep2_a = solver().solve(info([1, 2, 3]))["actions"][1]
    ep2_b = solver().solve(info([7, 2]))["actions"][1]
    assert torch.equal(ep2_a, ep2_b)
    assert not torch.equal(solver(prop=False).solve(info([7, 2]))["actions"][1], ep2_b)  # the proposal moved it
    assert not torch.equal(solver(43).solve(info([2]))["actions"][0], ep2_a)  # another cem_seed: another replay
    only_a = ProposalInit(h, m, "only").wrap(RecordingSolver()).solve(info([1, 2, 3]))["actions"][1]
    only_b = ProposalInit(h, m, "only").wrap(RecordingSolver()).solve(info([2]))["actions"][0]
    assert torch.equal(only_a, only_b)


# ----------------------------------------------------------------------------- refusals and start rows


@pytest.mark.parametrize("kw, msg", [
    (dict(proposal="h.pt", oracle_init=True, start_episodes=[1]), "oracle_init"),
    (dict(proposal_mode="only"), "only applies with a proposal"),
    (dict(proposal="h.pt", proposal_mode="warm", start_episodes=[1]), "proposal_mode must be"),
    (dict(proposal="h.pt"), "held-out start rows"),
    (dict(proposal="h.pt", distractor=object(), start_episodes=[1]), "distractor/fovea"),
    (dict(proposal="h.pt", proposal_mode="shuffled", start_episodes=[1], batch=1), "at least 2 envs"),
    (dict(proposal="h.pt", proposal_mode="shuffled", start_episodes=[1], num_eval=26, batch=25), "at least 2 envs"),
    (dict(proposal="h.pt", proposal_mode="shuffled_goal", start_episodes=[1], batch=1), "at least 2 envs"),
    (dict(start_episodes=[1], extra_eval=10), "extra_eval"),
])
def test_run_planning_refuses_nonsense_combinations(kw, msg):
    args = {"policy": "x", "num_eval": 4, "seed": 0, "batch": 2, "cache_dir": "/nonexistent", **kw}
    with pytest.raises(ValueError, match=msg):
        run_planning(**args)


def test_run_planning_refuses_a_proposal_without_a_world_model():
    with pytest.raises(ValueError, match="world-model policy"):
        run_planning("random", 4, 0, 2, "/nonexistent", proposal="h.pt", start_episodes=[1])


def recording(n_eps=40, ep_len=60, goal=25):
    rows_ep = np.repeat(np.arange(n_eps), ep_len)
    step = np.tile(np.arange(ep_len), n_eps)
    return step, rows_ep, {e: ep_len - goal - 1 for e in range(n_eps)}


def test_sample_start_rows_default_is_unchanged():
    step, rows_ep, max_start = recording()
    valid = np.nonzero(step <= np.array([max_start[e] for e in rows_ep]))[0]
    g = np.random.default_rng(42)
    legacy = np.sort(valid[g.choice(len(valid) - 1, size=50, replace=False)])
    assert np.array_equal(sample_start_rows(step, rows_ep, max_start, 50, 42), legacy)
    ext = sample_start_rows(step, rows_ep, max_start, 50, 42, extra_eval=20)
    assert np.array_equal(ext[:50], legacy) and len(np.unique(ext)) == 70


def test_sample_start_rows_held_out_episodes():
    step, rows_ep, max_start = recording()
    held = np.arange(0, 40, 4)
    a = sample_start_rows(step, rows_ep, max_start, 30, 42, start_episodes=held)
    b = sample_start_rows(step, rows_ep, max_start, 30, 42, start_episodes=held[::-1].copy())
    assert np.array_equal(a, b) and len(np.unique(a)) == 30 and (np.diff(a) > 0).all()  # deterministic, sorted
    assert np.isin(rows_ep[a], held).all() and (step[a] <= 34).all()  # only those episodes, room for the goal
    assert not np.array_equal(a, sample_start_rows(step, rows_ep, max_start, 30, 43, start_episodes=held))
    with pytest.raises(ValueError, match="not in the recording"):
        sample_start_rows(step, rows_ep, max_start, 5, 42, start_episodes=[3, 400])
    with pytest.raises(ValueError, match="only 35 start rows"):
        sample_start_rows(step, rows_ep, max_start, 36, 42, start_episodes=[3])


def test_sign_test_and_paired_counts():
    assert sign_test(0, 0) == 1.0 and sign_test(3, 3) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 / 1024) and sign_test(2, 9) == sign_test(9, 2)
    assert sign_test(9, 2) == pytest.approx(2 * sum(__import__("math").comb(11, k) for k in range(3)) / 2 ** 11)
    p = paired([1, 1, 0, 1, 0], [0, 1, 1, 0, 0])
    assert (p["won"], p["lost"], p["n"]) == (2, 1, 5) and p["diff"] == pytest.approx(0.2)


def test_proposal_eval_script_parses_and_rejects_unknown_modes():
    spec = importlib.util.spec_from_file_location("proposal_eval", REPO_ROOT / "scripts" / "diag" / "proposal_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod.parse(["--run", "r", "--h5", "x.h5", "--out", "o"])
    assert a.modes.split(",") == ["blind", "init", "only", "shuffled", "shuffled_goal"] and a.num_eval == 200  # no zero
    assert a.random_init is None
    with pytest.raises(SystemExit):
        mod.parse(["--run", "r", "--h5", "x.h5", "--out", "o", "--modes", "blind,oracle"])


# ----------------------------------------------------------------------------- frame cache (reader side)


def make_cache(d, frames_by_row: dict, done=True):
    """Write a frame cache the way the builder does: rows.npy (sorted), frames.u8 in that order, DONE."""
    d.mkdir(parents=True, exist_ok=True)
    rows = np.array(sorted(frames_by_row), dtype=np.int64)
    np.save(d / "rows.npy", rows)
    mm = np.stack([frames_by_row[int(r)] for r in rows]) if len(rows) else np.zeros((0,), np.uint8)
    mm.astype(np.uint8).tofile(d / "frames.u8")
    if done:
        (d / "DONE").touch()
    return d


def test_frame_cache_reads_any_order_with_repeats_and_refuses_missing_rows(tmp_path):
    from jepa_research.frame_cache import FrameCache

    rng = np.random.default_rng(0)
    src = {r: rng.integers(0, 256, (16, 16, 3), dtype=np.uint8) for r in (3, 7, 10, 20, 41)}
    c = FrameCache(make_cache(tmp_path / "c", src), frame_shape=(16, 16, 3))
    q = np.array([20, 3, 20, 41, 7])
    got = c[q]
    assert got.shape == (5, 16, 16, 3) and got.dtype == np.uint8 and len(c) == 5
    assert all(np.array_equal(got[i], src[int(r)]) for i, r in enumerate(q))
    assert np.array_equal(c[10], src[10])
    with pytest.raises(KeyError, match=r"2 rows are not in the frame cache .*\[4, 8\]"):
        c[np.array([3, 4, 8, 4])]
    with pytest.raises(FileNotFoundError, match="DONE"):
        FrameCache(make_cache(tmp_path / "half", src, done=False), frame_shape=(16, 16, 3))
    with pytest.raises(ValueError, match="bytes"):
        FrameCache(tmp_path / "c")  # default 224x224x3 frames: the file is the wrong size


class RecordingPixels:
    """Stands in for a frame cache: serves the h5's frames and records which rows were asked for."""

    def __init__(self, h5):
        with h5py.File(h5, "r") as f:
            self.px = f["pixels"][:]
        self.asked = []

    def positions(self, rows):
        return np.asarray(rows)

    def __getitem__(self, rows):
        self.asked.append(np.asarray(rows).copy())
        return self.px[np.asarray(rows)]


def test_proposal_rows_are_exactly_the_rows_training_encodes(tmp_path, monkeypatch):
    from jepa_research import evaluation
    from jepa_research.proposal import proposal_rows

    h5 = tiny_h5(tmp_path / "rec.h5")
    seen = []
    real = evaluation.encode_frames_h5

    def spy(model, h5_path, episodes, stride, *a, **kw):
        with h5py.File(h5_path, "r") as f:
            ln, off = f["ep_len"][:], f["ep_offset"][:]
        seen.append(np.concatenate([off[e] + np.arange(0, ln[e], stride) for e in episodes]))
        return real(model, h5_path, episodes, stride, *a, **kw)

    monkeypatch.setattr(evaluation, "encode_frames_h5", spy)
    kw = dict(max_pairs=10, val_pairs=5, seed=3)  # caps that pick a subset of the episodes
    rec = RecordingPixels(h5)
    train_proposal(NoteModel(), h5, [1, 4, 6], tmp_path / "out", run_name="x", checkpoint="w.pt", img_size=16,
                   hidden=8, depth=1, epochs=1, device="cpu", frame_cache=rec, log=lambda s: None, **kw)
    want = proposal_rows(h5, [1, 4, 6], **kw)
    assert np.array_equal(np.unique(np.concatenate(seen)), want)  # what encode_frames_h5 was asked to encode
    assert np.array_equal(np.unique(np.concatenate(rec.asked)), want)  # and the frames really came from the cache
    assert (np.diff(want) > 0).all() and len(want) < 8 * 12  # a strict subset of the recording
    full = proposal_rows(h5, [1, 4, 6], max_pairs=None, val_pairs=None)
    assert len(full) == 8 * 12  # no caps: every 5th frame of every episode


def test_training_from_a_frame_cache_matches_training_from_the_h5(tmp_path):
    from jepa_research.frame_cache import FrameCache
    from jepa_research.proposal import proposal_rows

    h5 = tiny_h5(tmp_path / "rec.h5")
    kw = dict(run_name="x", checkpoint="w.pt", img_size=16, hidden=8, depth=1, epochs=2, max_pairs=20,
              val_pairs=None, device="cpu", log=lambda s: None)
    rows = proposal_rows(h5, [1, 4], max_pairs=20, val_pairs=None)
    with h5py.File(h5, "r") as f:
        px = f["pixels"][:]
    cache = FrameCache(make_cache(tmp_path / "cache", {int(r): px[r] for r in rows}), frame_shape=(16, 16, 3))
    a, ma = train_proposal(NoteModel(), h5, [1, 4], tmp_path / "a", **kw)
    b, mb = train_proposal(NoteModel(), h5, [1, 4], tmp_path / "b", frame_cache=cache, **kw)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert ma == mb
    short = FrameCache(make_cache(tmp_path / "short", {int(r): px[r] for r in rows[:-1]}), frame_shape=(16, 16, 3))
    with pytest.raises(KeyError, match="not in the frame cache"):  # refused before any encoding
        train_proposal(NoteModel(), h5, [1, 4], tmp_path / "c", frame_cache=short, **kw)


# ----------------------------------------------------------------------------- random-encoder control


def tiny_lewm():
    from jepa_research.lewm import build_model, model_config
    from jepa_research.train import load_config

    torch.manual_seed(0)
    m = build_model(model_config(load_config([str(REPO_ROOT / "configs" / "smoke.yaml")]), 2)).eval()
    with torch.no_grad():  # look "trained": no parameter at its init value (LayerNorm weights are not all ones)
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.1)
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm1d):
                mod.running_mean.add_(1.0)
    return m


def test_randomize_encoder_resets_the_note_parts_only_and_is_deterministic():
    from jepa_research.proposal import ENCODER_PARTS, randomize_encoder

    m = tiny_lewm()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    names = randomize_encoder(m, 5)
    after = m.state_dict()
    enc = [k for k, _ in m.named_parameters() if k.split(".")[0] in ENCODER_PARTS]
    assert sorted(names) == sorted(enc) and any("cls_token" in k for k in enc) and any("position" in k for k in enc)
    assert all(not torch.equal(before[k], after[k]) for k in enc)  # every note-making weight changed
    rest = [k for k in after if k.split(".")[0] not in ENCODER_PARTS]
    assert rest and all(torch.equal(before[k], after[k]) for k in rest)  # predictor, action encoder: as trained
    bn = [k for k in after if k.startswith("projector") and k.endswith("running_mean")]
    assert bn and all(torch.equal(after[k], torch.zeros_like(after[k])) for k in bn)  # untrained BN statistics
    cls = next(v for k, v in after.items() if "cls_token" in k)
    assert 0.01 < float(cls.std()) < 0.04  # normal(0, 0.02)
    again = tiny_lewm()
    randomize_encoder(again, 5)
    assert all(torch.equal(after[k], v) for k, v in again.state_dict().items())  # same seed: same weights
    other = tiny_lewm()
    randomize_encoder(other, 6)
    assert not all(torch.equal(after[k], other.state_dict()[k]) for k in enc)
    x = torch.randn(2, 1, 3, 56, 56)
    with torch.no_grad():
        assert not torch.allclose(tiny_lewm().encode({"pixels": x})["emb"], m.encode({"pixels": x})["emb"])
    with pytest.raises(AttributeError, match="no .encoder"):
        randomize_encoder(NoteModel(), 0)


def test_random_init_only_tags_the_head_and_reads_the_same_frames(tmp_path):
    h5 = tiny_h5(tmp_path / "rec.h5")
    kw = dict(run_name="x", checkpoint="w.pt", img_size=16, hidden=8, depth=1, epochs=1, max_pairs=20,
              val_pairs=None, device="cpu", log=lambda s: None)
    ra, rb = RecordingPixels(h5), RecordingPixels(h5)
    a, ma = train_proposal(NoteModel(), h5, [1, 4], tmp_path / "a", frame_cache=ra, **kw)
    b, mb = train_proposal(NoteModel(), h5, [1, 4], tmp_path / "b", frame_cache=rb, random_init=7, **kw)
    assert ma["random_init"] is None and mb["random_init"] == 7
    assert load_proposal(tmp_path / "b" / "proposal_head.pt").meta["random_init"] == 7
    assert {k: v for k, v in ma.items() if k != "random_init"} == {k: v for k, v in mb.items() if k != "random_init"}
    assert all(np.array_equal(x, y) for x, y in zip(ra.asked, rb.asked))
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "diag" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_proposal_eval_random_init_allows_only_head_only_modes():
    mod = load_script("proposal_eval")
    base = ["--run", "r", "--h5", "x.h5", "--out", "o"]
    a = mod.parse([*base, "--random-init", "3"])
    assert a.random_init == 3 and a.modes == "only,zero" and a.frame_cache is None
    assert mod.parse([*base, "--modes", "zero,blind", "--frame-cache", "/c"]).frame_cache == "/c"
    for bad in ("init", "blind", "only,shuffled", "shuffled_goal"):
        with pytest.raises(SystemExit):
            mod.parse([*base, "--random-init", "3", "--modes", bad])
    h = mod.headline({"plan/all/success_pose15": 0.5, "plan/turn_needed/success_pose15": 0.25,
                      "plan/turn_needed/yaw_err_end_median": 12.0})
    assert h["success_pose15_all"] == 0.5 and h["success_pose15_turn_needed"] == 0.25
    assert h["yaw_err_end_median_turn_needed"] == 12.0 and np.isnan(h["success_pose15_must_move"])


def test_frame_cache_rows_script_parses():
    a = load_script("frame_cache_rows").parse(["--run", "r", "--h5", "x.h5", "--out", "rows.npy"])
    assert (a.stride, a.max_pairs, a.val_pairs, a.head_seed) == (5, 200_000, 20_000, 0)  # = proposal_eval's


# ----------------------------------------------------------------------------- do-nothing mode


def test_proposal_zero_executes_zeros_without_search_or_notes():
    class NoNotes(NoteModel):
        def encode(self, info):
            raise AssertionError("zero mode must not compute notes")

    h = head()
    h.forward = lambda *a: (_ for _ in ()).throw(AssertionError("zero mode must not run the head"))
    base = RecordingSolver()
    out = ProposalInit(h, NoNotes(), "zero").wrap(base).solve(info([1, 2, 3]))
    assert base.seen == [] and out["actions"].shape == (3, H, A) and not out["actions"].any()
    assert torch.equal(out["mean"][0], out["actions"])


# ----------------------------------------------------------------------------- init-mode cost audit


def test_init_mode_records_the_cost_of_the_heads_and_cems_plan_per_env_and_solve():
    from jepa_research.proposal import AUDIT_COLS

    h, m = head().requires_grad_(False), NoteModel()
    pi = ProposalInit(h, m, "init", n_envs=3)
    s = pi.wrap(RecordingSolver())
    x0 = info([1, 2, 3])
    out0 = s.solve(x0)
    x1 = info([2])  # the replan at step 25: env 1 only (the others succeeded)
    x1["pixels"] = x1["pixels"] + 0.5
    out1 = s.solve(x1)
    r = pi.audit_result()
    assert set(r) == set(AUDIT_COLS) and all(len(v) == 3 for v in r.values())
    plan0 = h(*planner_notes(m, x0))
    px0 = x0["pixels"][:, 0, 0]
    assert np.allclose(r["cost_head_0"], (plan0.pow(2).sum((1, 2)) + px0).numpy(), rtol=1e-5)
    assert np.allclose(r["cost_cem_0"], (out0["actions"].pow(2).sum((1, 2)) + px0).numpy(), rtol=1e-5)
    assert not np.allclose(r["cost_head_0"], r["cost_cem_0"])  # CEM moved the plan
    plan1 = h(*planner_notes(m, x1))
    assert r["cost_head_1"][1] == pytest.approx(float(plan1.pow(2).sum() + x1["pixels"][0, 0, 0]), rel=1e-5)
    assert r["cost_cem_1"][1] == pytest.approx(float(out1["actions"].pow(2).sum() + x1["pixels"][0, 0, 0]), rel=1e-5)
    assert np.isnan(r["cost_head_1"][[0, 2]]).all() and np.isnan(r["cost_cem_1"][[0, 2]]).all()
    # the audit never changes what is executed
    plain = ProposalInit(h, m, "init").wrap(RecordingSolver()).solve(x0)
    assert torch.equal(plain["actions"], out0["actions"])
    # a first solve that is not the whole batch cannot be lined up with the episodes: NaN, not a guess
    odd = ProposalInit(h, m, "init", n_envs=4)
    odd.wrap(RecordingSolver()).solve(x0)
    assert all(np.isnan(v).all() and len(v) == 4 for v in odd.audit_result().values())
    for mode in ("only", "shuffled"):  # only 'init' audits
        p = ProposalInit(h, m, mode, n_envs=3)
        p.wrap(RecordingSolver()).solve(x0)
        assert all(np.isnan(v).all() for v in p.audit_result().values())


def test_write_episodes_csv_keeps_the_proposal_cost_columns(tmp_path):
    import csv

    from jepa_research.cube_planning import write_episodes_csv

    n = 2
    res = {"row": [5, 9], "episode": [1, 2], "start_step": [0, 4], "success": [True, False],
           "rel_yaw_deg": np.zeros(n), "goal_yaw_change_deg": np.zeros(n), "move_cm": np.ones(n),
           "lifted_at_start": [0, 0], "contact_at_start": [0, 0], "cost_head_0": np.array([1.5, 2.0]),
           "cost_cem_0": np.array([1.0, 3.0]), "cost_head_1": np.array([np.nan, 0.5]),
           "cost_cem_1": np.array([np.nan, 0.25])}
    write_episodes_csv(res, tmp_path / "e.csv")
    rows = list(csv.DictReader(open(tmp_path / "e.csv")))
    assert rows[0]["cost_head_0"] == "1.5" and rows[1]["cost_cem_1"] == "0.25" and rows[0]["cost_cem_1"] == "nan"


def test_corruption_report_lists_what_cem_spoiled():
    from jepa_research.proposal import corruption_report

    rows = [10, 20, 30, 40, 50]
    facts = {"rows": rows, "move_cm": [1.0, 8.0, 8.0, 8.0, 8.0], "goal_yaw_change_deg": [0.0, 0.0, 20.0, 20.0, 0.0]}
    only = {**facts, "success": [True, True, True, False, False]}
    init = {**facts, "success": [True, False, False, True, False],
            "audit": {"cost_head_0": [1, 2, 3, 4, 5], "cost_cem_0": [1, 1, 4, 3, 5],
                      "cost_head_1": [np.nan, 2, 2, np.nan, 1], "cost_cem_1": [np.nan, 1, 3, np.nan, 1]}}
    c = corruption_report(init, only)
    assert (c["init_lost_vs_only"], c["init_won_vs_only"], c["lost_cem_cheaper"]) == (2, 1, 1)
    e = {d["row"]: d for d in c["episodes"]}
    assert set(e) == {20, 30} and e[20]["cem_cheaper"] and not e[30]["cem_cheaper"]
    assert e[30]["turn_needed"] and not e[20]["turn_needed"] and e[20]["must_move"]
    assert (e[20]["cost_head_0"], e[20]["cost_cem_0"], e[20]["cost_head_1"], e[20]["cost_cem_1"]) == (2, 1, 2, 1)
    assert c["must_move"] == {"n": 4, "init_lost_vs_only": 2, "init_won_vs_only": 1, "lost_cem_cheaper": 1}
    assert c["turn_needed"] == {"n": 2, "init_lost_vs_only": 1, "init_won_vs_only": 1, "lost_cem_cheaper": 0}
    no_audit = corruption_report({k: v for k, v in init.items() if k != "audit"}, only)
    assert all(np.isnan(d["cost_head_0"]) and not d["cem_cheaper"] for d in no_audit["episodes"])
    with pytest.raises(ValueError, match="other start rows"):
        corruption_report(init, {**only, "rows": rows[::-1]})
