"""I20: the action prior (src/jepa_research/action_prior.py ActionPrior) and the CEM solver that uses it
(src/jepa_research/prior_cem.py). No simulator: a toy world model whose cost is known."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from stable_worldmodel.solver.cem import CEMSolver

from jepa_research.action_prior import ActionPrior, check_no_leak, fit_action_stats
from jepa_research.prior_cem import PriorCEMSolver, PriorSpec, make_prior_solver

D, H, A = 25, 5, 5  # numbers per block, plan horizon (blocks), numbers per env action


class ToyModel(torch.nn.Module):
    """cost = squared distance of the plan to a target plan (or a constant); records every candidate batch."""

    def __init__(self, target=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.target = target
        self.seen = []

    def get_cost(self, info, cands):
        self.seen.append(cands.clone())
        if self.target is None:
            return torch.zeros(cands.shape[:2], dtype=cands.dtype, device=cands.device)
        return ((cands - self.target) ** 2).sum((2, 3))


def solver(cls=CEMSolver, model=None, n_envs=2, **kw):
    s = cls(model if model is not None else ToyModel(torch.full((H, D), 0.7)),
            **{"batch_size": 1, "num_samples": 64, "n_steps": 4, "topk": 8, "seed": 7, **kw})
    s.configure(action_space=Box(-np.inf, np.inf, shape=(n_envs, A)), n_envs=n_envs,
                config=SimpleNamespace(horizon=H, action_block=A))
    return s


def recording(n_eps=80, blocks_per_ep=10, seed=0, scale=1.0):
    """Actions whose 5-step blocks are strongly correlated (as the real ones are), with a non-zero mean."""
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(D, D)) * 0.4 + np.eye(D)
    blocks = scale * rng.normal(size=(n_eps * blocks_per_ep, D)) @ mix.T + np.linspace(-1, 1, D)
    actions = blocks.reshape(-1, A)  # time-major inside a block, as the planner flattens
    episodes = np.repeat(np.arange(n_eps), blocks_per_ep * A)
    return actions, episodes


def prior(exclude=(3, 7), scale=1.0):
    acts, eps = recording(scale=scale)
    stats = fit_action_stats(acts, eps, exclude=exclude, block=A)
    return ActionPrior(stats, planning_episodes=list(exclude)), stats


def info(n=2):
    return {"x": torch.zeros(n, 1)}


# --- the default path ----------------------------------------------------------------------------------

def test_prior_solver_without_a_prior_is_bit_identical_to_stock_cem():
    for init in (None, torch.full((2, 2, D), 0.3)):  # fresh plan, and a warm-started prefix
        a, b = solver(CEMSolver), solver(PriorCEMSolver)
        ra, rb = a.solve(info(), init_action=init), b.solve(info(), init_action=init)
        assert torch.equal(ra["actions"], rb["actions"]) and ra["costs"] == rb["costs"]
        assert torch.equal(ra["var"][0], rb["var"][0])
        assert all(torch.equal(x, y) for x, y in zip(a.model.seen, b.model.seen))


def test_prior_and_spec_come_together():
    p, _ = prior()
    with pytest.raises(ValueError, match="both"):
        solver(PriorCEMSolver, prior=p)
    with pytest.raises(ValueError, match="both"):
        solver(PriorCEMSolver, spec=PriorSpec("sample", clip=3.0))


# --- the prior itself ----------------------------------------------------------------------------------

def test_penalty_is_zero_at_the_data_mean_and_is_mahalanobis_squared_over_d():
    p, stats = prior()
    mean_plan = torch.as_tensor(np.tile(stats.mean, (H, 1)), dtype=torch.float32)
    assert float(p.penalty(mean_plan)) == pytest.approx(0.0, abs=1e-6)
    rng = np.random.default_rng(1)
    plans = stats.mean + rng.normal(size=(3, H, D))
    want = (stats.mahalanobis(plans) ** 2 / D).mean(-1)
    assert np.allclose(p.penalty(torch.as_tensor(plans, dtype=torch.float32)).numpy(), want, rtol=1e-3)
    with pytest.raises(ValueError, match="numbers per block"):
        p.penalty(torch.zeros(H, D - 1))


def test_statistics_that_saw_a_planning_episode_are_refused():
    acts, eps = recording()
    leaky = fit_action_stats(acts, eps, exclude=[], block=A)
    with pytest.raises(ValueError, match="planning episodes"):
        ActionPrior(leaky, planning_episodes=[3, 7])
    with pytest.raises(ValueError, match="planning episodes"):
        check_no_leak(leaky, np.array([7]))
    with pytest.raises(ValueError, match="needs the planning episodes"):
        ActionPrior(leaky, planning_episodes=None)
    clean = fit_action_stats(acts, eps, exclude=[3, 7], block=A)
    check_no_leak(clean, [3, 7])  # fine
    assert not np.isin([3, 7], ActionPrior(clean, [3, 7]).stats.fit_episodes).any()


def test_spec_refuses_nonsense():
    assert PriorSpec.from_args("cost") == PriorSpec("cost", 1.0, 0.0)
    assert PriorSpec.from_args("corr") == PriorSpec("corr", 0.0, 3.0)
    assert PriorSpec.from_args("sample", clip=0) == PriorSpec("sample", 0.0, 0.0)
    for bad in (dict(mode="nope"), dict(mode="cost", weight=0.0), dict(mode="cost", weight=-1.0),
                dict(mode="cost", weight=1.0, clip=2.0), dict(mode="sample", weight=1.0),
                dict(mode="corr", clip=-1.0), dict(mode="cost", weight=float("nan"))):
        with pytest.raises(ValueError):
            PriorSpec(**bad)


def test_solver_refuses_statistics_of_another_block_size():
    acts, eps = recording()
    st = fit_action_stats(acts[:, :4], eps, exclude=[3], block=A)  # 20 numbers per block
    with pytest.raises(ValueError, match="numbers per block"):
        solver(PriorCEMSolver, prior=ActionPrior(st, [3]), spec=PriorSpec("sample", clip=3.0))
    with pytest.raises(ValueError, match="wraps CEM"):
        make_prior_solver({"_target_": "stable_worldmodel.solver.MPPISolver"}, ToyModel(), None, None)


# --- the three modes -----------------------------------------------------------------------------------

def test_cost_mode_adds_the_weighted_penalty_and_pulls_plans_to_the_data():
    p, stats = prior(scale=0.3)  # a narrow recording, so stock CEM's start (all zeros) is far from it
    flat = ToyModel()  # the model is indifferent: only the prior ranks plans
    s = solver(PriorCEMSolver, model=flat, prior=p, spec=PriorSpec("cost", weight=2.0), num_samples=300,
               n_steps=15, topk=30)
    cands = torch.as_tensor(stats.mean + np.random.default_rng(2).normal(size=(1, 4, H, D)), dtype=torch.float32)
    assert torch.allclose(s._cost(info(1), cands), 2.0 * p.penalty(cands))
    flat.seen.clear()
    out = s.solve(info())
    at_zero = float(p.penalty(torch.zeros(1, H, D)))
    assert float(p.penalty(out["actions"]).max()) < 0.35 * at_zero  # pulled toward the recorded actions (0.24 here)
    assert len(flat.seen[0][0]) == 300  # sampling itself is stock: zero-mean unit noise at the first step
    assert abs(float(flat.seen[0][0, 1:].mean())) < 0.05 and abs(float(flat.seen[0][0, 1:].std()) - 1) < 0.05


def test_sample_mode_starts_from_the_data_and_clips():
    p, stats = prior()
    k = 1.0
    m = ToyModel(torch.full((H, D), 5.0))  # the goal pulls far outside the clip box
    s = solver(PriorCEMSolver, model=m, prior=p, spec=PriorSpec("sample", clip=k), num_samples=200, n_steps=6)
    s.solve(info())
    mu, sd = torch.as_tensor(p.mean, dtype=torch.float32), torch.as_tensor(p.std, dtype=torch.float32)
    first = m.seen[0][0]
    assert torch.allclose(first[0], mu.expand(H, D), atol=1e-6)  # sample 0 = the initial mean = data mean
    for c in m.seen:
        assert bool(((c >= mu - k * sd - 1e-5) & (c <= mu + k * sd + 1e-5)).all())
    assert bool(torch.isclose(m.seen[-1], mu + k * sd, atol=1e-5).any())  # the box is binding
    no_clip = ToyModel(torch.full((H, D), 5.0))
    solver(PriorCEMSolver, model=no_clip, prior=p, spec=PriorSpec("sample", clip=0.0), num_samples=200).solve(info())
    assert bool((no_clip.seen[0] > mu + k * sd).any())


def test_corr_samples_have_the_data_covariance_and_sample_mode_does_not():
    p, stats = prior()
    covs = {}
    for mode in ("corr", "sample"):
        m = ToyModel()
        solver(PriorCEMSolver, model=m, n_envs=1, prior=p, spec=PriorSpec(mode, clip=0.0), num_samples=40000,
               n_steps=1).solve(info(1))
        x = m.seen[0][0, 1:].double().numpy()  # sample 0 is the mean
        for h in (0, H - 1):
            assert np.allclose(x[:, h].mean(0), stats.mean, atol=0.1)
        covs[mode] = np.cov(x[:, 2], rowvar=False)
    rel = lambda c: np.linalg.norm(c - stats.cov) / np.linalg.norm(stats.cov)
    assert rel(covs["corr"]) < 0.05
    assert rel(covs["sample"]) > 0.3  # independent noise: right spread, no correlations
    assert np.allclose(np.diag(covs["sample"]), np.diag(stats.cov), rtol=0.05)


def test_prior_cem_is_deterministic_for_a_seed():
    p, _ = prior()
    a = solver(PriorCEMSolver, prior=p, spec=PriorSpec("corr", clip=3.0)).solve(info())
    b = solver(PriorCEMSolver, prior=p, spec=PriorSpec("corr", clip=3.0)).solve(info())
    assert torch.equal(a["actions"], b["actions"])


# --- eval_run / eval_summary wiring --------------------------------------------------------------------

def _args(**kw):
    base = dict(action_prior=None, action_prior_weight=None, action_prior_clip=None, action_prior_tag=None,
                action_prior_only=False, skip_planning=False, run="/x", hf=None)
    return argparse.Namespace(**{**base, **kw})


def test_eval_run_action_prior_flags():
    from eval_run import action_prior_spec

    assert action_prior_spec(_args()) == (None, None)
    assert action_prior_spec(_args(action_prior="cost")) == (PriorSpec("cost", 1.0, 0.0), "cost")
    spec, tag = action_prior_spec(_args(action_prior="corr", action_prior_clip=2.0, action_prior_tag="corr-k2"))
    assert spec == PriorSpec("corr", 0.0, 2.0) and tag == "corr-k2"
    for bad in (dict(action_prior_only=True), dict(action_prior_weight=1.0), dict(action_prior_tag="x"),
                dict(action_prior="cost", skip_planning=True), dict(action_prior="cost", action_prior_clip=3.0),
                dict(action_prior="sample", action_prior_weight=0.5), dict(action_prior="cost", action_prior_weight=-1),
                dict(action_prior="cost", action_prior_tag="Bad Tag")):
        with pytest.raises(SystemExit):
            action_prior_spec(_args(**bad))


def test_contact_split():
    from jepa_research.cube_planning import summarize_contact

    out = summarize_contact([1, 0, 1, 1, 0], {"move_cm": [10, 10, 10, 1, 10], "contact_at_start": [1, 0, 0, 0, 1]})
    assert out["plan/must_move_contact/n"] == 2 and out["plan/must_move_contact/success"] == 0.5
    assert out["plan/must_move_nocontact/n"] == 2 and out["plan/must_move_nocontact/success"] == 0.5


def test_summary_shows_the_action_prior_next_to_clean(tmp_path):
    import json

    from eval_summary import summarize

    m = {"plan/all/success": 0.75, "plan/all/n": 200, "plan/must_move/success": 0.6, "plan/must_move/n": 125,
         "plan/turn_needed/success": 0.5, "plan/turn_needed/n": 48, "plan/must_move_nocontact/success": 0.28,
         "plan/audit/gap_k1_over_onestep_failure": 18.7, "plan/audit/ood_cem_failure": 11.1,
         "plan/actionprior/cost/all/success": 0.8, "plan/actionprior/cost/all/n": 200,
         "plan/actionprior/cost/must_move/success": 0.7, "plan/actionprior/cost/must_move/n": 125,
         "plan/actionprior/cost/turn_needed/success": 0.5, "plan/actionprior/cost/turn_needed/n": 48,
         "plan/actionprior/cost/must_move_nocontact/success": 0.4,
         "plan/actionprior/cost/audit/gap_k1_over_onestep_failure": 6.0,
         "plan/actionprior/cost/audit/ood_cem_failure": 5.0}
    d = tmp_path / "cube-sigreg-idm-s0"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"name": d.name, "arm": "cube-sigreg-idm", "seed": 0, "metrics": m,
                                                "actionprior": {"cost": {"mode": "cost", "weight": 1.0, "clip": 0.0}}}))
    md = summarize(tmp_path)
    assert "| cube-sigreg-idm-s0 + actionprior cost | 80 [" in md
    row = next(line for line in md.splitlines() if line.startswith("| cube-sigreg-idm-s0 | cost (w 1)"))
    assert "28 → 40" in row and "18.7 → 6.0" in row and "11.1 → 5.0" in row


def test_prior_solver_takes_lewms_cem_settings():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from jepa_research.lewm import LEWM_DIR

    with initialize_config_dir(config_dir=str(LEWM_DIR / "config" / "eval"), version_base=None):
        cfg = compose(config_name="cube", overrides=["seed=42", "policy=x", "+cache_dir=/tmp"])
    d = {**OmegaConf.to_container(cfg.solver, resolve=True), "device": "cpu"}
    p, _ = prior()
    s = make_prior_solver(d, ToyModel(), p, PriorSpec("corr", clip=3.0))
    assert isinstance(s, PriorCEMSolver) and (s.num_samples, s.n_steps, s.topk, s.batch_size) == (300, 30, 30, 1)
    assert s.var_scale == 1.0 and s.spec.mode == "corr"
