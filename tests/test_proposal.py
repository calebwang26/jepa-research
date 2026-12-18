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
    assert a.modes.split(",") == ["blind", "init", "only", "shuffled", "shuffled_goal"] and a.num_eval == 200
    with pytest.raises(SystemExit):
        mod.parse(["--run", "r", "--h5", "x.h5", "--out", "o", "--modes", "blind,oracle"])
