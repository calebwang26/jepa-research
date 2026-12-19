"""I22 reality fitness (jepa_research.reality_fitness, scripts/diag/reality_fitness.py)."""
import json
import shutil
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research import precision as P
from jepa_research import reality_fitness as rf
from jepa_research.lewm import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts" / "diag"))


def pairs(E=40, per=2, D=12, seed=0, good=6):
    """Pairs where the dream is right in the first `good` directions and worse than 'nothing changes' in the rest."""
    g = np.random.default_rng(seed)
    n = E * per
    ep = np.repeat(np.arange(E), per)
    z0, dz = g.normal(size=(n, D)), g.normal(size=(n, D))
    z = z0 + dz
    noise = np.where(np.arange(D) < good, 0.1, 2.0)
    return {"episode": ep, "z0": z0, "z": z, "zhat": z + noise * g.normal(size=(n, D))}


# ----------------------------------------------------------------------------- maths


def test_skill_is_the_briefs_formula():
    p = pairs()
    _, e, c = rf.episode_sums(p["zhat"], p["z"], p["z0"], p["episode"])
    want = 1 - ((p["zhat"] - p["z"]) ** 2).sum(0) / ((p["z"] - p["z0"]) ** 2).sum(0)
    np.testing.assert_allclose(rf.skill(e.sum(0), c.sum(0)), want)
    # "nothing changes" scores exactly 0, a perfect dream 1
    _, e, c = rf.episode_sums(p["z0"], p["z"], p["z0"], p["episode"])
    np.testing.assert_allclose(rf.skill(e.sum(0), c.sum(0)), 0, atol=1e-12)
    _, e, c = rf.episode_sums(p["z"], p["z"], p["z0"], p["episode"])
    np.testing.assert_allclose(rf.skill(e.sum(0), c.sum(0)), 1)
    # a direction that never moves: 0 if the dream agrees, very negative if it invents change; never nan
    s = rf.skill(np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 2.0]))
    assert s[0] == 0 and s[1] < -1e6 and s[2] == 0.5


def test_basis_rotates_the_directions_and_keeps_the_totals():
    p = pairs()
    U = np.linalg.qr(np.random.default_rng(1).normal(size=(12, 12)))[0]
    _, e, c = rf.episode_sums(p["zhat"], p["z"], p["z0"], p["episode"])
    _, eu, cu = rf.episode_sums(p["zhat"], p["z"], p["z0"], p["episode"], U)
    np.testing.assert_allclose(eu.sum(), e.sum())
    np.testing.assert_allclose(cu.sum(), c.sum())
    np.testing.assert_allclose(eu.sum(0)[3], (((p["zhat"] - p["z"]) @ U[:, 3]) ** 2).sum())


def test_hard_rule_cuts_only_what_fails_in_both_halves():
    half = rf.halves(10)
    assert half.sum() == 5 and np.array_equal(half, rf.halves(10))
    chg = np.ones((10, 3))
    err = np.empty((10, 3))
    err[:, 0] = 0.5                       # good in both halves
    err[:, 1] = 1.5                       # bad in both
    err[:, 2] = np.where(half, 5.0, 0.5)  # bad overall (pooled skill < 0) but fine in one half: flips sign
    assert rf.skill(err.sum(0), chg.sum(0))[2] < 0
    assert rf.cut_directions(err, chg).tolist() == [False, True, False]


def test_describe_finds_a_planted_spectrum_and_calls_noise_noise():
    p = pairs()
    _, e, c = rf.episode_sums(p["zhat"], p["z"], p["z0"], p["episode"])
    d = rf.describe(e, c, n_boot=300, n_splits=20)
    assert d["n_skill_le0"] == 6 == d["n_cut_both_halves"] == d["n_surely_le0"]
    assert d["n_skill_le0_ci95"] == [6, 6] and set(d["order_worst_first"][:6]) == set(range(6, 12))
    assert d["skill_sorted"] == sorted(d["skill"]) and d["split_half_rank_corr"]["median"] > 0.7
    assert d["error_share_largest"]["50"] > 0.98 and d["error_share_lowest_skill"]["50"] > 0.98
    # every direction equally good: the ranking is sampling noise and the split-half check says so
    g = np.random.default_rng(0)
    flat = rf.describe(g.chisquare(1, (200, 60)), g.chisquare(1, (200, 60)), n_boot=100, n_splits=40)
    assert abs(flat["split_half_rank_corr"]["median"]) < 0.25
    assert flat["error_share_largest"]["50"] < 0.6


def test_agreement_of_two_spectra():
    a = np.arange(40.0)
    assert rf.agreement(a, a) == {"rank_corr": pytest.approx(1), "worst10_overlap": 1, "worst25_overlap": 1}
    r = rf.agreement(a, a[::-1])
    assert r["rank_corr"] == pytest.approx(-1) and r["worst10_overlap"] == r["worst25_overlap"] == 0


def test_arrival_flags():
    #                     never      in plan 0     at 25        in plan 1     at 50
    step = np.array([-1, -1,   7, 7,   25, 25,   30, 30,   50, 50])
    plan = np.tile([0, 1], 5)
    f = rf.arrival_flags(step, plan)
    assert f["arrived_before"].tolist() == [0, 0, 0, 1, 0, 1, 0, 0, 0, 0]
    # solved at the plan's very last step: ordinary planning does see where that plan ended
    assert f["cut_short"].tolist() == [0, 0, 1, 1, 0, 1, 0, 1, 0, 0]


# ----------------------------------------------------------------------------- the practice rows


def test_dev_rows_never_share_an_episode_with_the_test_rows(tmp_path):
    from test_eval import make_cube_like_h5

    from jepa_research.cube_planning import planning_starts

    h5 = make_cube_like_h5(tmp_path / "c.h5", n_eps=30)
    d = rf.dev_positions(h5, 8, 20)
    rows, eps = planning_starts(h5, 8, 42, extra=20)
    first, _ = planning_starts(h5, 8, 42)
    assert np.array_equal(rows[:8], first) and len(np.unique(rows)) == 28  # the test rows stay as they were
    assert not set(eps[d["positions"]]) & set(eps[:8]) and set(eps[d["dropped"]]) <= set(eps[:8])
    assert len(d["dropped"]) and len(d["dropped"]) + len(d["positions"]) == 20


# ----------------------------------------------------------------------------- recording

H, BLOCK, D = 5, 5, 3


class ToyModel(torch.nn.Module):
    """A note is the frame's 3 numbers; the dream adds the plan's block sums (exact) plus 1 on dim 2."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def encode(self, info):
        return {"emb": info["pixels"].float()}

    def get_cost(self, infos, cand):
        z0 = infos["pixels"][0, 0, -1].float()
        steps = cand[0, 0].float().reshape(H, BLOCK, D).sum(1).cumsum(0)
        pred = z0 + steps + torch.tensor([0.0, 0.0, 1.0])
        infos["predicted_emb"] = torch.cat([z0[None], pred])[None, None]
        infos["goal_emb"] = infos["goal"][:, 0].float()
        return ((pred[-1] - infos["goal_emb"][0, -1]) ** 2).sum()[None, None]


class ToyWorld:
    """Positions move by the action. Env 0 'succeeds' at step 7. stop=True freezes it there (ordinary planning)."""

    def __init__(self, stop):
        self.x, self.goal = np.array([[0.0] * D, [10.0] * D]), np.full((2, 1, D), 3.0)
        self.stop, self.t = stop, 0
        self.ok = np.zeros((2, 1), bool)

    def infos(self):
        return {"pixels": self.x[:, None].copy(), "goal": self.goal.copy(), "success": self.ok.copy(),
                "terminated": self.ok & self.stop}

    def run(self, policy, budget=50):
        for _ in range(budget):
            a = policy(self.infos())
            live = ~(self.ok & self.stop)[:, 0]
            self.x[live] += a[live]
            self.t += 1
            if self.t == 7:
                self.ok[0] = True
        return self.infos()


class ToySolver:
    device, dtype, batch_size = "cpu", torch.float32, 1

    def solve(self, info, init_action=None):  # a plan that depends only on what the planner sees
        n = len(info["pixels"])
        g = torch.Generator().manual_seed(int(info["pixels"].sum().item() * 1000) % 2**31)
        return {"actions": torch.randn(n, H, BLOCK * D, generator=g)}


class ToyPolicy:
    def __init__(self, solver, recorder=None):
        self.solver, self.rec, self.buf, self.taken = solver, recorder, [[], []], []

    def _prepare_info(self, info):
        return {k: torch.from_numpy(v) for k, v in info.items()}

    def __call__(self, info):
        if self.rec is not None:
            self.rec.on_step(self, info)
        live = [i for i in range(2) if not info["terminated"][i, 0]]
        todo = [i for i in live if not self.buf[i]]
        if todo:
            # each env solved on its own, as with episode seeding
            acts = {i: self.solver.solve({k: torch.from_numpy(v[[i]]) for k, v in info.items()})["actions"] for i in todo} \
                if self.rec is None else None
            if acts is None:
                out = self.solver.solve({k: torch.from_numpy(v) for k, v in info.items()})["actions"]
                acts = {i: out[[k]] for k, i in enumerate(todo)}
            for i in todo:
                self.buf[i] = list(acts[i].reshape(H * BLOCK, D).numpy())
        a = np.stack([self.buf[i].pop(0) if i in live else np.full(D, np.nan) for i in range(2)])
        self.taken.append(a)
        return a


class PerEnvSolver(ToySolver):
    def solve(self, info, init_action=None):
        outs = [ToySolver.solve(self, {k: v[[i]] for k, v in info.items()}) for i in range(len(info["pixels"]))]
        return {"actions": torch.cat([o["actions"] for o in outs])}


def toy_record():
    model, solver = ToyModel(), PerEnvSolver()
    rec = rf.PlanRecorder(model, 2, H, BLOCK, 50)
    rec.wrap_solver(solver)
    pol, world = ToyPolicy(solver, rec), ToyWorld(stop=False)
    rec.finish(world.run(pol))
    return rec, pol


def test_recorder_pairs_each_dream_with_the_frame_really_reached():
    rec, _ = toy_record()
    r = rec.result()
    assert r["z0"].shape == (4, D) and r["zhat"].shape == r["z"].shape == (4, H, D) and r["z"].dtype == np.float32
    assert r["env"].tolist() == [0, 0, 1, 1] and r["plan"].tolist() == [0, 1, 0, 1]
    # the toy dream is exact on dims 0, 1 and off by exactly 1 on dim 2, at every horizon of every plan
    np.testing.assert_allclose(r["zhat"] - r["z"], np.broadcast_to([0, 0, 1.0], (4, H, D)), atol=1e-4)
    np.testing.assert_allclose(r["z0"][1], r["z"][0, -1])  # the second plan starts where the first one ended
    np.testing.assert_allclose(r["z0"][2], 10.0)
    np.testing.assert_allclose(r["zg"], 3.0)
    assert r["success_step"].tolist() == [7, 7, -1, -1]


def test_recording_does_not_change_the_planners_actions():
    """Same actions as ordinary planning: for the unsolved env throughout, for the solved one until it would stop."""
    _, recorded = toy_record()
    plain = ToyPolicy(PerEnvSolver())
    ToyWorld(stop=True).run(plain)
    a, b = np.stack(recorded.taken), np.stack(plain.taken)
    np.testing.assert_array_equal(a[:, 1], b[:, 1])
    np.testing.assert_array_equal(a[:7, 0], b[:7, 0])
    assert np.isnan(b[7:, 0]).all() and np.isfinite(a[:, 0]).all()


def test_recorder_refuses_a_world_that_stops_at_success():
    solver = PerEnvSolver()
    rec = rf.PlanRecorder(ToyModel(), 2, H, BLOCK, 50)
    rec.wrap_solver(solver)
    with pytest.raises(RuntimeError, match="terminate_at_goal=False"):
        ToyWorld(stop=True).run(ToyPolicy(solver, rec))
    with pytest.raises(ValueError, match="whole plans"):
        rf.PlanRecorder(ToyModel(), 2, H, BLOCK, 40)


def test_run_planning_refuses_to_record_what_it_cannot():
    from jepa_research.cube_planning import run_planning

    for kw in ({"audit": True}, {"seeding": "batch"}, {"oracle_init": True}):
        with pytest.raises(ValueError, match="record=True needs"):
            run_planning("x.pt", record=True, **kw)


# ----------------------------------------------------------------------------- actions and labels (format 2)

ACT = 5
FACT_DIMS = {"privileged_block_0_pos": 3, "privileged_block_0_yaw": 1, "proprio_effector_pos": 3,
             "proprio_gripper_opening": 1, "proprio_gripper_contact": 1}


def real_planner_record(tmp_path, facts_seed=0, touches=()):
    """The real WorldModelPolicy, CEM and a tiny LeWM on a stand-in world whose frames depend on the actions
    and whose simulator facts are random numbers. Returns (record, model, actions taken, facts per step)."""
    from types import SimpleNamespace

    import gymnasium as gym
    import stable_worldmodel as swm
    from conftest import SMOKE, fake_data
    from sklearn.preprocessing import StandardScaler

    from jepa_research.train import Trainer, load_config

    n, budget = 2, 50
    tr = Trainer(load_config([SMOKE]), data=fake_data(), run_dir=tmp_path / "run")
    model = tr.model.eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():  # LeWM's action gates start at zero, so an untrained predictor ignores its actions
        for p in model.predictor.parameters():
            if not p.any():
                p.normal_(0, 0.1, generator=g)
    adim = next(m for m in model.action_encoder.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear)))
    adim = getattr(adim, "in_channels", None) or adim.in_features
    act = adim // BLOCK
    g = np.random.default_rng(facts_seed)
    facts = [{c: g.uniform(0, 0.4, (n, d)) for c, d in FACT_DIMS.items()} for _ in range(budget + 1)]
    for t, env in touches:
        facts[t]["proprio_gripper_contact"][env] = 0.9
    stale = {c: np.full((n, d), 99.0) for c, d in FACT_DIMS.items()}  # what the info dict holds at step 0
    scaler = StandardScaler().fit(np.random.default_rng(1).normal(0.3, 2.0, (100, act)))
    solver = swm.solver.CEMSolver(model=model, num_samples=8, n_steps=2, topk=3, device="cpu", seed=0)
    rec = rf.PlanRecorder(model, n, H, BLOCK, budget, start_facts=facts[0])
    rec.wrap_solver(solver)

    class Policy(swm.policy.WorldModelPolicy):  # as run_planning's PaintedPolicy
        def get_action(self, info, **kw):
            rec.on_step(self, info)
            a = super().get_action(info, **kw)
            rec.on_action(a)
            return a

    pol = Policy(solver=solver, config=swm.PlanConfig(horizon=H, receding_horizon=H, action_block=BLOCK, warm_start=True),
                 process={"action": scaler})
    pol.set_env(SimpleNamespace(num_envs=n, action_space=gym.spaces.Box(-1, 1, (n, act), np.float32),
                                single_action_space=gym.spaces.Box(-1, 1, (act,), np.float32)))
    base = np.random.default_rng(2).normal(size=(n, 1, 3, 56, 56)).astype(np.float32)
    x, taken = np.zeros(n), []

    def info(t):
        f = stale if t == 0 else facts[t]
        return {"pixels": base + x[:, None, None, None, None].astype(np.float32), "goal": base[::-1].copy(),
                "action": np.zeros((n, 1, act), np.float32), "success": np.zeros((n, 1), bool),
                "terminated": np.zeros(n, bool), **{c.replace("_", "/", 1): v[:, None].copy() for c, v in f.items()}}

    for t in range(budget):
        a = pol.get_action(info(t))
        taken.append(np.array(a))
        x = x + np.asarray(a).sum(1) / 50
    rec.finish(info(budget))
    return rec.result(), model, np.stack(taken, 1), facts, scaler


def test_saved_actions_replayed_from_z0_give_zhat(tmp_path):
    r, model, taken, _, scaler = real_planner_record(tmp_path)
    act = taken.shape[-1]
    assert r["actions"].shape == (4, H, BLOCK * act) and r["actions"].dtype == np.float32
    with torch.no_grad():
        emb = model.action_encoder(torch.from_numpy(r["actions"]))
        z = P.planner_dream(model, torch.from_numpy(r["z0"])[:, None], emb, context=1, k=H, window=3)
        other = P.planner_dream(model, torch.from_numpy(r["z0"])[:, None], emb.flip(0), context=1, k=H, window=3)
    np.testing.assert_allclose(z.numpy(), r["zhat"], atol=1e-4)
    assert np.abs(other.numpy() - r["zhat"]).max() > 1e-3  # the check can fail: another plan's actions do not fit
    # raw = exactly what the environment was handed, in order, and the same plan in the robot's own units
    assert r["actions_raw"].shape == (4, H, BLOCK, act)
    np.testing.assert_array_equal(r["actions_raw"].reshape(2, 50, act), taken)
    back = scaler.inverse_transform(r["actions"].reshape(-1, act)).reshape(r["actions_raw"].shape)
    np.testing.assert_allclose(back, r["actions_raw"], atol=1e-5)


def test_labels_are_the_simulator_facts_at_the_block_boundaries(tmp_path):
    # env 0 touches only between two boundaries (step 13); env 1 exactly at the end of its first plan (step 25)
    r, _, _, facts, _ = real_planner_record(tmp_path, touches=[(13, 0), (25, 1)])
    assert r["label_cube_pos"].shape == r["label_gripper_pos"].shape == (4, H + 1, 3)
    for name, col in rf.LABEL_FACTS.items():
        for row, (env, plan) in enumerate(zip(r["env"], r["plan"])):
            want = np.stack([facts[plan * 25 + j * BLOCK][col][env] for j in range(H + 1)])
            np.testing.assert_array_equal(r[name][row].reshape(H + 1, -1), want)  # the start included: not the stale 99s
    assert r["label_contact_in_block"].tolist() == [[False, False, True, False, False], [False] * 5,
                                                    [False] * 4 + [True], [False] * 5]
    assert (r["label_gripper_contact"][0] < rf.TOUCH).all()  # the touch at step 13 is invisible at the boundaries


def test_labels_do_not_reach_the_planner(tmp_path):
    a, _, ta, _, _ = real_planner_record(tmp_path / "a", facts_seed=0)
    b, _, tb, _, _ = real_planner_record(tmp_path / "b", facts_seed=1, touches=[(3, 0), (30, 1)])
    np.testing.assert_array_equal(ta, tb)
    for k in a:
        assert np.array_equal(a[k], b[k]) != k.startswith("label_"), k


def test_recorder_labels_need_every_fact():
    with pytest.raises(ValueError, match="proprio_gripper_opening"):
        rf.PlanRecorder(ToyModel(), 2, H, BLOCK, 50, start_facts={c: 0 for c in FACT_DIMS if "opening" not in c})
    rec, _ = toy_record()  # without start_facts: a record without labels
    assert not [k for k in rec.result() if k.startswith("label_")]


def test_spectrum_and_fit_never_see_labels_and_read_old_records(cube, tmp_path, monkeypatch):
    """The same plans as a format-1 file, with labels, and with garbage labels: identical results, and no
    label_ array is even read from the file."""
    import reality_fitness as cli

    ckpt, h5 = cube
    old = make_record(tmp_path / "old" / "record_g1.npz", ckpt, h5)
    arrays, meta = rf.load_record(old)
    assert "format" not in meta and "actions" not in arrays
    n = len(arrays["plan"])
    paths = [old]
    for name, fill in (("new", 0.0), ("garbage", np.nan)):
        lab = {k: np.full((n, H + 1), fill) for k in (*rf.LABEL_FACTS, "label_contact_in_block")}
        paths.append(tmp_path / name / "record_g1.npz")
        rf.save_record(paths[-1], {**arrays, "actions": np.zeros((n, H, 25), "f4"), **lab}, {**meta, "format": 2})
    assert not [k for k in rf.load_record(paths[1])[0] if k.startswith("label_")]
    assert {"label_cube_pos", "label_contact_in_block"} <= set(rf.load_record(paths[1], labels=True)[0])
    read = []
    get = np.lib.npyio.NpzFile.__getitem__
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", lambda self, k: (read.append(k), get(self, k))[1])
    out = []
    for p in paths:
        r = cli.main(["spectrum", "--record", str(p), "--boot", "20", "--splits", "3"])
        fits = [rf.load_fit(f)[0] for f in cli.main(["fit", "--record", str(p)])]
        out.append((json.dumps(r["bases"], default=str), [{k: v for k, v in f.items() if v is not None} for f in fits]))
    assert "zhat" in read and not [k for k in read if k.startswith("label_")]
    for js, fits in out[1:]:
        assert js == out[0][0]
        for f, f0 in zip(fits, out[0][1]):
            assert f.keys() == f0.keys() and all(np.array_equal(f[k], f0[k]) for k in f)


# ----------------------------------------------------------------------------- the commands


@pytest.fixture
def cube(smoke_cfg, tmp_path):
    from test_eval import make_cube_like_h5

    from jepa_research.train import Trainer

    h5 = make_cube_like_h5(tmp_path / "c.h5", n_eps=40)
    tr = Trainer(smoke_cfg(f"data.dataset.name={h5}", "data.dataset.frameskip=3", "img_size=32",
                           "data.dataset.keys_to_load=[pixels,action,observation]",
                           "data.dataset.keys_to_cache=[action,observation]"), run_dir=tmp_path / "run")
    tr.epoch = 1
    tr.save()
    OmegaConf.save(tr.cfg, tmp_path / "run" / "config.yaml")  # as train.main does
    return tmp_path / "run" / "checkpoints" / "weights_epoch_1.pt", h5


def test_record_then_spectrum_commands(cube, tmp_path, monkeypatch, capsys):
    import reality_fitness as cli

    from jepa_research import cube_planning
    from jepa_research.data import load_dataset
    from jepa_research.evaluation import load_model, val_episodes

    ckpt, h5 = cube
    calls = []

    def fake(policy, num_eval, seed, batch, cache, only=None, extra_eval=0, start_at=None, model_hook=None, record_sink=None, **kw):
        calls.append({"only": only, "extra": extra_eval, "start_at": start_at, **kw})
        rows, eps = cube_planning.planning_starts(h5, num_eval, seed, extra=extra_eval)
        if start_at is not None:
            rows, eps = start_at, cube_planning.episode_and_step(h5)[0][start_at]
        model_hook(load_model(policy, "cpu")[0])
        n, g = len(only), np.random.default_rng(0)
        pos = np.repeat(only, 2)
        z0, dz = g.normal(size=(2 * n, 192)), g.normal(size=(2 * n, 5, 192)).cumsum(1)
        z = z0[:, None] + dz
        bad = np.where(np.arange(192) < 20, 3.0, 0.3)
        step = np.where(np.arange(n) % 2, 7, -1)
        zero = np.zeros(n)
        return {"row": rows[only], "episode": eps[only], "start_step": zero, "position": only, "seconds": 1.0,
                "success": step > 0, "rel_yaw_deg": zero, "goal_yaw_change_deg": zero, "move_cm": zero,
                "lifted_at_start": zero, "contact_at_start": zero,
                "record": {"position": pos, "plan": np.tile([0, 1], n), "z0": z0.astype("f4"), "zg": z0.astype("f4"),
                           "z": z.astype("f4"), "zhat": (z + bad * dz * g.normal(size=dz.shape)).astype("f4"),
                           "success_step": np.repeat(step, 2)}}

    monkeypatch.setattr(cube_planning, "run_planning", fake)
    args = ["record", "--policy", str(ckpt), "--out", str(tmp_path / "o"), "--h5", str(h5), "--test-rows", "6", "--dev-rows", "40"]
    path = cli.main(args)
    assert calls[0]["record"] is True and calls[0]["seeding"] == "episode" and calls[0]["extra"] == 40
    rec, meta = rf.load_record(path)
    test_eps = set(cube_planning.planning_starts(h5, 6, 42)[1].tolist())
    assert len(meta["dropped_positions"]) and not set(rec["episode"].tolist()) & test_eps
    assert not set(meta["train_episodes"]) & test_eps and meta["train_episodes_sha256"] == P.episode_hash(meta["train_episodes"])
    assert meta["checkpoint_identity"]["sha256"] == P.file_sha256(ckpt) and rec["cut_short"].sum() == 2 * rec["arrived_before"].sum()
    cli.main(args)
    assert len(calls) == 1 and "already done" in capsys.readouterr().out
    # whose notes they are, in the form proposal.check_fingerprint reads
    from jepa_research.proposal import check_fingerprint

    check_fingerprint(meta, load_model(ckpt, "cpu")[0])
    # a practice round (I23): its own rows, one per episode, clear of the protocol rows and of the validation split
    pr = ["record", "--policy", str(ckpt), "--out", str(tmp_path / "o"), "--h5", str(h5), "--practice-round", "1"]
    monkeypatch.setattr("jepa_research.practice.PROTOCOL", (6, 10))
    path1 = cli.main([*pr, "--practice-rows", "3"])
    rec1, meta1 = rf.load_record(path1)
    assert path1.name == "record_p1.npz" and len(calls[-1]["start_at"]) == 3 and calls[-1]["extra"] == 0
    assert (meta1["practice_round"], meta1["practice_rows"], meta1["format"]) == (1, 3, 2)
    assert "random_plans" not in meta1 and "random_plans" not in calls[-1]
    # its coverage control: the same rows, random candidates, a file of its own name
    rand = cli.main([*pr, "--practice-rows", "3", "--random-plans"])
    recr, metar = rf.load_record(rand)
    assert rand.name == "record_p1_random.npz" and metar["random_plans"] is True and calls[-1]["random_plans"] is True
    assert (recr["row"] == rec1["row"]).all()
    with pytest.raises(SystemExit, match="--practice-round"):
        cli.main([*args, "--random-plans"])
    cfg = OmegaConf.load(ckpt.parent.parent / "config.yaml")
    kept = set(cube_planning.planning_starts(h5, 6, 42, extra=10)[1].tolist()) | set(val_episodes(load_dataset(cfg), cfg).tolist())
    assert len(rec1["episode"]) == 6 and sorted(set(rec1["episode"].tolist())) == meta1["train_episodes"]
    assert len(meta1["train_episodes"]) == 3 and not set(meta1["train_episodes"]) & kept
    check_fingerprint(meta1, load_model(ckpt, "cpu")[0])
    smoke = cli.main([*pr, "--practice-rows", "3", "--limit", "2"])
    assert smoke.name == "record_p1_smoke2.npz" and list(calls[-1]["only"]) == [0, 1] and len(calls[-1]["start_at"]) == 3
    # a box reclaimed half-way: the batches made so far are kept, and the same command plans only the rest
    whole, part = rf.load_record(path1, labels=True)[0], tmp_path / "o" / "record_p1.parts"
    path1.unlink()
    made_by = {"checkpoint": meta1["checkpoint_identity"]["sha256"], "recording": meta1["recording"]["index_sha256"], "weights": None,
               "seed": 42, "positions": [0, 1, 2], "practice_round": 1, "practice_rows": 3}
    first = {k: v[whole["position"] < 2] for k, v in whole.items() if k not in ("row", "episode", "start_step", "arrived_before", "cut_short")}
    rf.save_record(part / "00000.npz", first, made_by)
    (part / "00002.tmp.npz").write_bytes(b"cut off while writing")
    cli.main([*pr, "--practice-rows", "3"])
    again, meta2 = rf.load_record(path1, labels=True)
    assert list(calls[-1]["only"]) == [2] and not part.exists() and meta2["rows_from_parts"] == 2
    assert meta2["train_episodes"] == meta1["train_episodes"]
    for k in ("position", "plan", "row", "episode", "start_step"):
        assert np.array_equal(again[k], whole[k])
    assert np.array_equal(again["z"][:4], whole["z"][:4])
    path1.unlink()
    rf.save_record(part / "00000.npz", first, {**made_by, "checkpoint": "another"})
    with pytest.raises(SystemExit, match="batches of another recording"):
        cli.main([*pr, "--practice-rows", "3"])
    shutil.rmtree(part)
    cli.main([*pr, "--practice-rows", "3"])
    with pytest.raises(SystemExit, match="another number of practice rows"):
        cli.main([*pr, "--practice-rows", "2"])
    with pytest.raises(SystemExit, match="go together"):
        cli.main(pr)
    capsys.readouterr()
    # spectrum, with I16 fits on the same checkpoint for the expert comparison and the pca basis
    prov = {"checkpoint_identity": P.checkpoint_identity(ckpt), "recording": P.recording_identity(h5)}
    g = torch.Generator().manual_seed(0)
    U = torch.linalg.qr(torch.randn(192, 192, generator=g))[0]
    for name, u in (("static", None), ("static-pca", U)):
        P.Precision(torch.rand(5, 192, generator=g), U=u, provenance=prov, change=torch.ones(5, 192)).save(tmp_path / f"{name}.pt")
    sp = ["spectrum", "--record", str(path), "--boot", "50", "--splits", "5"]
    r = cli.main([*sp, "--expert", str(tmp_path / "static.pt"), "--expert-pca", str(tmp_path / "static-pca.pt")])
    out = capsys.readouterr().out
    assert "HARD RULE" in out and "basis pca" in out
    raw = r["bases"]["raw"]
    assert raw["subsets"]["all"]["n_cut_both_halves"] == 20 == raw["subsets"]["all"]["n_skill_le0"]
    assert set(raw["agreement_with_all"]) >= {"not_arrived", "as_in_ordinary_planning"}
    assert "spearman_skill_vs_expert_err" in raw["expert_clips"] and "n_skill_le0" in r["bases"]["pca"]["expert_clips"]
    js = json.loads((tmp_path / "o" / "spectrum_g1.json").read_text())
    assert js["pairs"]["all"] == len(rec["plan"]) and len(js["bases"]["pca"]["subsets"]["all"]["skill"]) == 192
    cli.main(sp)  # without the I16 fits: own basis, said out loud
    assert "NOTE pca basis" in capsys.readouterr().out
    # an I16 fit from another checkpoint, or with its bases swapped, is refused
    with pytest.raises(SystemExit, match="expected a fit with --basis raw"):
        cli.main([*sp, "--expert", str(tmp_path / "static-pca.pt")])
    other = {**prov, "checkpoint_identity": {**prov["checkpoint_identity"], "sha256": "0"}}
    P.Precision(torch.ones(5, 192), provenance=other).save(tmp_path / "other.pt")
    with pytest.raises(SystemExit, match="does not belong to this record"):
        cli.main([*sp, "--expert", str(tmp_path / "other.pt")])


def test_i16_fit_keeps_the_real_change_for_the_expert_skill(tmp_path):
    g = torch.Generator().manual_seed(0)
    now, real = torch.randn(50, 6, generator=g), torch.randn(50, 5, 6, generator=g)
    data = {"now": now, "real": real, "pred": real + 0.5}
    for basis in ("raw", "pca"):
        p = P.fit_static(data, basis)
        c = real[:, 4] - now
        torch.testing.assert_close(p.change[4], ((c if p.U is None else c @ p.U) ** 2).mean(0))
        p.save(tmp_path / "p.pt")
        torch.testing.assert_close(P.Precision.load(tmp_path / "p.pt").change, p.change)


# ----------------------------------------------------------------------------- selection and re-planning


def toy_fit(D=40, n=8, **kw):
    g = np.random.default_rng(0)
    skill = np.linspace(-1, 1, D)
    return {"U": None, "cut": np.arange(D) < n, "skill": skill, "err_mean": g.uniform(0.1, 5, D),
            "expert_skill": g.permutation(skill), **kw}


def test_every_condition_has_mean_weight_one_and_the_right_count():
    f = toy_fit()
    assert rf.condition_weights(f, "uniform") is None
    for c in ("hard", "soft", "random", "anti", "expert", "expert_n"):
        w = rf.condition_weights(f, c)
        assert w.mean() == pytest.approx(1, abs=1e-5) and (w >= 0).all(), c
    assert np.array_equal(rf.condition_weights(f, "hard") == 0, f["cut"])
    assert np.array_equal(np.flatnonzero(rf.condition_weights(f, "anti") == 0), np.arange(32, 40))  # the fittest 8
    r = [rf.condition_weights(f, "random", s) for s in (0, 0, 1)]
    assert all((w == 0).sum() == 8 for w in r) and np.array_equal(r[0], r[1]) and not np.array_equal(r[0], r[2])
    assert np.array_equal(rf.condition_weights(f, "expert") == 0, f["expert_skill"] <= 0)
    assert (rf.condition_weights(f, "expert_n") == 0).sum() == 8
    assert not (rf.random_cut(40, 5) & ~rf.random_cut(40, 9)).any()  # a larger count only adds
    with pytest.raises(ValueError, match="needs I16's expert fit"):
        rf.condition_weights({**f, "expert_skill": None}, "expert")
    with pytest.raises(ValueError, match="nothing left"):
        rf.mask_weights(np.ones(4, bool))


def test_odd_cut_counts_need_a_look():
    assert "fewer than 5" in rf.odd_cut(np.arange(40) < 4) and "more than half" in rf.odd_cut(np.arange(40) < 21)
    assert rf.odd_cut(np.arange(40) < 5) is None and rf.odd_cut(np.arange(40) < 20) is None


def test_generation_two_adds_to_the_cuts():
    p = pairs()
    rec = {**p, "zhat": p["zhat"][:, None], "z": p["z"][:, None]}
    prev = np.arange(12) < 2
    f = rf.fit_selection(rec, previous_cut=prev)
    assert f["failing_now"].tolist() == [False] * 6 + [True] * 6 and np.array_equal(f["cut"], prev | f["failing_now"])


def test_sign_test():
    t = rf.sign_test([1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0])
    assert (t["won"], t["lost"]) == (6, 0) and t["p"] == pytest.approx(2 / 64)
    assert rf.sign_test([1, 0], [1, 0])["p"] == 1.0
    assert rf.sign_test([1, 1], [0, 0], [True, False])["won"] == 1


def test_weighted_cost_in_a_basis():
    from jepa_research.cube_planning import weighted_criterion

    g = torch.Generator().manual_seed(0)
    info = {"predicted_emb": torch.randn(1, 3, 4, 6, generator=g), "goal_emb": torch.randn(1, 3, 1, 6, generator=g)}
    U = torch.linalg.qr(torch.randn(6, 6, generator=g))[0].numpy()
    d = info["predicted_emb"][..., -1, :] - info["goal_emb"][..., -1, :]

    def cost(*a):
        m = torch.nn.Module()
        weighted_criterion(m, *a)
        return m.criterion(info)

    w = np.array([0, 0, 1.5, 1.5, 1.5, 1.5], np.float32)
    torch.testing.assert_close(cost(np.ones(6, np.float32), U), d.pow(2).sum(-1))  # a rotation alone changes nothing
    torch.testing.assert_close(cost(w, U), ((d @ torch.from_numpy(U)) ** 2 * torch.from_numpy(w)).sum(-1))
    torch.testing.assert_close(cost(w), (d ** 2 * torch.from_numpy(w)).sum(-1))
    with pytest.raises(ValueError, match="cost_basis"):
        cost(w, U[:3])


def make_record(path, ckpt, h5, n_bad=20, gen=1, weights=None, episodes=None):
    from jepa_research.cube_planning import planning_starts

    d = rf.dev_positions(h5, 6, 40)
    rows, eps = planning_starts(h5, 6, 42, extra=40)
    pos = np.repeat(d["positions"], 2)
    g = np.random.default_rng(gen)
    z0, dz = g.normal(size=(len(pos), 192)), g.normal(size=(len(pos), 5, 192))
    bad = np.where(np.arange(192) < n_bad, 3.0, 0.3)
    z = z0[:, None] + dz
    tr = sorted(set(eps[d["positions"]].tolist())) if episodes is None else episodes
    rf.save_record(path, {"z0": z0.astype("f4"), "z": z.astype("f4"), "zhat": (z + bad * g.normal(size=z.shape)).astype("f4"),
                          "episode": eps[pos], "plan": np.tile([0, 1], len(pos) // 2),
                          "success_step": np.repeat(np.where(np.arange(len(pos) // 2) % 2, 7, -1), 2)},
                   {"generation": gen, "cost_weights": weights, "policy": str(ckpt), "limit": 0, "test_rows": 6, "plan_seed": 42,
                    "checkpoint_identity": P.checkpoint_identity(ckpt), "recording": P.recording_identity(h5),
                    "train_episodes": tr, "train_episodes_sha256": P.episode_hash(tr)})
    return path


def test_fit_replan_and_generation_two_commands(cube, tmp_path, monkeypatch, capsys):
    import reality_fitness as cli

    from jepa_research import cube_planning

    ckpt, h5 = cube
    out, calls = tmp_path / "o", []
    out.mkdir()

    def fake(policy, num_eval, seed, batch, cache, only=None, **kw):
        calls.append(kw)
        rows, eps = cube_planning.planning_starts(h5, num_eval, seed)
        n = num_eval
        w = kw.get("cost_dim_weights")
        ok = np.ones(n, bool) if w is not None and (w[:20] == 0).all() else np.arange(n) % 2 == 0
        one = np.ones(n)
        res = {"row": rows, "episode": eps, "start_step": one, "success": ok, "seconds": 1.0, "rel_yaw_deg": one,
               "move_cm": 9 * one, "goal_yaw_change_deg": 60 * one, "final_yaw_err_deg": 5 * one, "final_dist_cm": one,
               "pred_end_cost": one, "real_end_cost": 2 * one, "expert_rank": 0.5 * one,
               "lifted_at_start": 0 * one, "contact_at_start": 0 * one}
        return res if w is None else {**res, "pred_end_plain": 3 * one, "real_end_plain": 4 * one}

    monkeypatch.setattr(cube_planning, "run_planning", fake)
    monkeypatch.setattr(cube_planning, "summarize_audit", lambda res: {"plan/audit/expert_rank": 0.5})
    prov = {"checkpoint_identity": P.checkpoint_identity(ckpt), "recording": P.recording_identity(h5),
            "train_episodes": [0], "train_episodes_sha256": P.episode_hash([0])}
    test_eps = set(cube_planning.planning_starts(h5, 6, 42)[1].tolist())
    free = [e for e in range(40) if e not in test_eps][:3]
    prov.update(train_episodes=free, train_episodes_sha256=P.episode_hash(free))
    err = torch.full((5, 192), 0.5)
    err[:, 100:110] = 2.0
    P.Precision(err, provenance=prov, change=torch.ones(5, 192)).save(tmp_path / "static.pt")
    rec = make_record(out / "record_g1.npz", ckpt, h5)
    raw, pca = cli.main(["fit", "--record", str(rec), "--expert", str(tmp_path / "static.pt")])
    assert "basis raw: the hard rule cuts 20 of 192" in capsys.readouterr().out
    go = ["replan", "--policy", str(ckpt), "--h5", str(h5), "--out", str(out)]
    d = cli.main([*go, "--fit", str(raw)])
    assert [k.replace("g1_raw_", "") for k in d["runs"]] == ["uniform", "hard", "soft", "random0", "anti", "expert"]
    # uniform goes through the planner with no weight argument at all: the protocol's own path
    assert "cost_dim_weights" not in calls[0] and "cost_basis" not in calls[0] and calls[0]["seeding"] == "episode"
    assert np.flatnonzero(calls[5]["cost_dim_weights"] == 0).tolist() == list(range(100, 110))
    assert d["paired"]["g1_raw_hard vs uniform"]["all"]["won"] == 3 and "g1_raw_hard vs g1_raw_random0" in d["paired"]
    assert (out / "planning_g1_raw_hard.csv").exists() and "end_plain/dream_wrong" in d["runs"]["g1_raw_hard"]["metrics"]
    cli.main([*go, "--fit", str(raw)])
    assert len(calls) == 6  # everything skipped
    # the other basis shares uniform; a fit without an expert measurement cannot run `expert`
    d = cli.main([*go, "--fit", str(pca), "--conditions", "uniform,hard,random", "--random-seeds", "2", "--allow-odd-cut"])
    assert {"g1_pca_hard", "g1_pca_random0", "g1_pca_random1"} <= set(d["runs"]) and calls[-1]["cost_basis"].shape == (192, 192)
    # generation 2: the record must have been planned with generation 1's hard weights
    with pytest.raises(SystemExit, match="not planned with"):
        cli.main(["fit", "--record", str(make_record(out / "bad.npz", ckpt, h5, gen=2, weights={"fit_sha256": "0"})),
                  "--previous", str(raw)])
    r2 = make_record(out / "record_g2_raw.npz", ckpt, h5, 25, gen=2, weights={"fit_sha256": P.file_sha256(raw)})
    (f2,) = cli.main(["fit", "--record", str(r2), "--previous", str(raw)])
    f, m = rf.load_fit(f2)
    assert m["generation"] == 2 and f["cut"].sum() == 25 and f["expert_skill"] is not None
    with pytest.raises(SystemExit, match="stops after generation 2"):
        cli.main(["record", "--policy", str(ckpt), "--h5", str(h5), "--out", str(out), "--fit", str(f2)])


def test_replan_refuses_leaks_other_checkpoints_and_odd_counts(cube, tmp_path, monkeypatch):
    import reality_fitness as cli

    from jepa_research import cube_planning

    ckpt, h5 = cube
    monkeypatch.setattr(cube_planning, "run_planning", lambda *a, **k: pytest.fail("planned anyway"))

    def go(**kw):
        raw = cli.main(["fit", "--record", str(make_record(tmp_path / "r.npz", ckpt, h5, **kw))])[0]
        return ["replan", "--policy", str(ckpt), "--h5", str(h5), "--out", str(tmp_path / "x"), "--fit", str(raw)]

    with pytest.raises(SystemExit, match="fewer than 5"):
        cli.main(go(n_bad=3))
    with pytest.raises(SystemExit, match="more than half"):
        cli.main(go(n_bad=120))
    leak = cube_planning.planning_starts(h5, 6, 42)[1][:1].tolist()
    with pytest.raises(SystemExit, match="episode"):
        cli.main([*go(episodes=leak), "--allow-odd-cut"])
    args = go()
    other = tmp_path / "other.pt"
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    torch.save({"x": 1, "sd": sd} if not isinstance(sd, dict) else {**sd, "extra_": torch.zeros(1)}, other)
    args[args.index("--policy") + 1] = str(other)
    with pytest.raises(SystemExit, match="checkpoint"):
        cli.main(args)
