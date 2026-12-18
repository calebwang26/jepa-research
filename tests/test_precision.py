"""I16 precision-weighted planning (jepa_research.precision)."""
import json
import sys

import numpy as np
import pytest
import torch

from conftest import fake_data
from jepa_research import precision as P
from jepa_research.lewm import REPO_ROOT
from jepa_research.train import Trainer

sys.path.insert(0, str(REPO_ROOT / "scripts"))


@pytest.fixture
def model(smoke_cfg, fake):
    return Trainer(smoke_cfg(), data=fake()).model.eval()


@pytest.fixture
def source(smoke_cfg, fake, tmp_path):
    """A finished tiny run: config.yaml + checkpoints/weights_epoch_1.pt."""
    run = tmp_path / "src"
    Trainer(smoke_cfg("trainer.max_steps=2"), data=fake(), run_dir=run).fit()
    return run


def info(B=2, S=5, ctx=1, k=5, D=192, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"predicted_emb": torch.randn(B, S, ctx + k, D, generator=g),
            "goal_emb": torch.randn(B, S, 1, D, generator=g),
            "emb": torch.randn(B, ctx, D, generator=g)[:, None].expand(B, S, ctx, D)}


# ----------------------------------------------------------------------------- weights


def test_weights_normalise_to_mean_one_within_bounds():
    g = torch.Generator().manual_seed(0)
    s2 = torch.rand(3, 192, generator=g).pow(4) * 10 + 1e-3  # very uneven: clipping is active
    w = P.normalised_weights(s2)
    torch.testing.assert_close(w.double().mean(-1), torch.ones(3, dtype=torch.float64), rtol=0, atol=1e-6)
    assert w.min() >= 0.25 - 1e-6 and w.max() <= 4 + 1e-6
    assert (w <= 0.25 + 1e-6).any() and (w >= 4 - 1e-6).any()  # both bounds bind here
    # higher error variance -> lower weight (order kept)
    i = torch.argsort(s2[0])
    assert (w[0][i].diff() <= 1e-6).all()
    # unclipped: exactly proportional to 1/sigma^2, mean 1
    w0 = P.normalised_weights(s2, clip=None)
    torch.testing.assert_close(w0.double().mean(-1), torch.ones(3, dtype=torch.float64))
    r = w0 * (s2 + P.EPS)  # w proportional to 1 / (sigma^2 + eps)
    torch.testing.assert_close(r, r[..., :1].expand_as(r), rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError):
        P.normalised_weights(s2, clip=(2, 4))


def test_uniform_sigma_reproduces_lewm_cost_exactly(model):
    d = info()
    ref = model.criterion(dict(d))  # LeWM's own JEPA.criterion
    torch.testing.assert_close(P.lewm_cost(d["predicted_emb"], d["goal_emb"]), ref, rtol=0, atol=0)
    prec = P.Precision(torch.full((5, 192), 0.37))
    assert torch.equal(P.normalised_weights(prec.var), torch.ones(5, 192))
    install = P.install_precision(model, prec)
    assert torch.equal(install.criterion(dict(d)), ref)


def test_off_by_default(model):
    import inspect

    from jepa_research.cube_planning import run_planning

    sig = inspect.signature(run_planning).parameters
    assert sig["precision"].default is None and sig["precision_penalty"].default == 0.0
    before = model.criterion
    assert P.install_precision(model, None) is model
    assert model.criterion == before and "criterion" not in vars(model)  # still the class's method


def test_weighted_cost_and_pca_basis():
    d = info()
    var = torch.rand(5, 192) + 0.1
    w = P.normalised_weights(var[-1] + P.EPS)
    diff = d["predicted_emb"][..., -1, :] - d["goal_emb"][..., -1, :]
    torch.testing.assert_close(P.precision_cost(P.Precision(var), d), (w * diff ** 2).sum(-1))
    # PCA basis with uniform variance = the plain Euclidean cost (rotation)
    Q, _ = torch.linalg.qr(torch.randn(192, 192, dtype=torch.float64))
    prec = P.Precision(torch.ones(5, 192), U=Q.float())
    torch.testing.assert_close(P.precision_cost(prec, d), (diff ** 2).sum(-1), rtol=1e-4, atol=1e-3)


def test_gaming_guards():
    head = P.PrecisionHead(192, 5, 16)
    pred_head = P.Precision(torch.ones(5, 192), head=head, head_input="pred")
    with pytest.raises(ValueError, match="nll"):
        P.precision_cost(pred_head, info())
    with pytest.raises(ValueError, match="penalty"):
        P.precision_cost(P.Precision(torch.ones(5, 192)), info(), penalty=0.1)
    # nll with a candidate-dependent head: finite, and the penalty changes the ranking input
    c0 = P.precision_cost(pred_head, info(), mode="nll")
    c1 = P.precision_cost(pred_head, info(), mode="nll", penalty=1.0)
    assert c0.shape == (2, 5) and torch.isfinite(c1).all() and not torch.equal(c0, c1)


def test_head_bounds_in_nll_mode():
    """A head that claims huge uncertainty cannot shrink the cost below the cap."""
    head = P.PrecisionHead(192, 5, 16)
    with torch.no_grad():
        head.net[-1].bias.fill_(50.0)  # sigma^2 = e^50
    prec = P.Precision(torch.ones(5, 192), head=head, head_input="pred")
    d = info()
    diff = d["predicted_emb"][..., -1, :] - d["goal_emb"][..., -1, :]
    lv = torch.full((192,), float(np.log(4.0)))  # capped at ref / w_min = 4
    torch.testing.assert_close(P.precision_cost(prec, d, mode="nll"), (diff ** 2 / 4).sum(-1) + lv.sum(),
                               rtol=1e-5, atol=1e-4)


# ----------------------------------------------------------------------------- imagination = the planner's


def test_planner_dream_matches_lewm_rollout(model):
    """From 1 real note with a window of 3, our imagination equals LeWM's rollout (what CEM scores)."""
    B, k = 2, 5
    g = torch.Generator().manual_seed(1)
    pixels = torch.randn(B, 1, 1, 3, 56, 56, generator=g)
    actions = torch.randn(B, 1, k, 10, generator=g)
    with torch.no_grad():
        ref = model.rollout({"pixels": pixels.clone()}, actions.clone(), history_size=3)["predicted_emb"][:, 0]
        enc = model.encode({"pixels": pixels[:, 0], "action": actions[:, 0]})
        ours = P.planner_dream(model, enc["emb"], enc["act_emb"], 1, k, 3)
    torch.testing.assert_close(ours, ref[:, 1:])


# ----------------------------------------------------------------------------- fitting


def test_static_fit_on_tiny_model(model):
    loader = fake_data(n_train=12, n_val=4, batch_size=4, t=6).train
    data = P.collect(model, loader, context=1, horizon=5, window=3, img_size=56, device="cpu")
    assert data["pred"].shape == (12, 5, 192) and data["now"].shape == (12, 192)
    prec = P.fit_static(data)
    torch.testing.assert_close(prec.var, (data["pred"] - data["real"]).pow(2).mean(0))
    cal = P.calibration(prec, data)
    for k in range(1, 6):  # in-sample, static variance = actual mean squared error
        assert cal[f"k{k}"]["ratio_pred_over_actual"] == pytest.approx(1.0, rel=1e-4)
    pca = P.fit_static(data, "pca")
    torch.testing.assert_close(pca.U.T @ pca.U, torch.eye(192), atol=1e-4, rtol=0)
    # total error is basis-free
    assert float(pca.var[-1].sum()) == pytest.approx(float(prec.var[-1].sum()), rel=1e-4)


@pytest.mark.parametrize("mode,basis,head_input", [("static", "raw", "real"), ("head", "pca", "real"),
                                                   ("head", "raw", "pred")])
def test_fit_precision_on_a_finished_run(mode, basis, head_input, source, tmp_path):
    data = fake_data(n_train=12, n_val=8, batch_size=4, t=6)
    path = P.fit_precision(source, mode, 5, basis, head_input, steps=30, device="cpu", data=data, log=None)
    assert path == source / "precision" / f"{P.precision_name(mode, basis, head_input)}.pt"
    js = json.loads(path.with_suffix(".json").read_text())
    assert js["mode"] == mode and js["context"] == 1 and js["window"] == 3 and len(js["var_per_dim"]) == 5
    assert set(js["calibration_val"]) == {f"k{k}" for k in range(1, 6)}
    assert "ratio_pred_over_actual" in js["calibration_val"]["k5"]
    prec = P.Precision.load(path)
    assert prec.mode == mode and prec.candidate_dependent == (head_input == "pred")
    from jepa_research.evaluation import load_model, pick_checkpoint

    model, _ = load_model(pick_checkpoint(source))
    P.install_precision(model, prec, "nll" if prec.candidate_dependent else "weighted")
    c = model.criterion(info(S=3))
    assert c.shape == (2, 3) and torch.isfinite(c).all()


# ----------------------------------------------------------------------------- the solver calls our cost


def test_eval_run_refuses_a_leaky_precision_file(smoke_cfg, tmp_path):
    """A precision file deliberately fitted on a planning episode: eval_run stops before planning."""
    import subprocess

    from omegaconf import OmegaConf
    from test_eval import make_cube_like_h5

    from jepa_research.cube_planning import planning_episodes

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
    plan = sorted(planning_episodes(h5, 3, 42).tolist())
    leaky = run / "precision" / "leaky.pt"
    P.Precision(torch.ones(5, 192), settings={"context": 1}).save(leaky, {"train_episodes": [plan[0]]})
    unknown = run / "precision" / "unknown.pt"
    P.Precision(torch.ones(5, 192), settings={"context": 1}).save(unknown)  # no fit episodes listed
    for name, msg in (("leaky", "precision leak"), ("unknown", "lists no fit episodes")):
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_run.py"), "--run", str(run), "--skip-probes",
                            "--skip-drift", "--device", "cpu", "--out", str(tmp_path / "eval"), "--plan-episodes", "3",
                            "--precision", name], capture_output=True, text=True, cwd=REPO_ROOT)
        assert r.returncode != 0 and msg in r.stderr, r.stderr[-800:]
        assert "planning:" not in r.stdout  # stopped before any planning


def test_start_rows_is_lewms_sampling():
    """cube_planning.start_rows (copied from I14, PR #59) = the loop it replaced in run_planning."""
    rng = np.random.default_rng(0)
    lens = rng.integers(30, 80, size=40)
    rows_ep = np.repeat(np.arange(40), lens)
    step = np.concatenate([np.arange(n) for n in lens])
    from jepa_research.cube_planning import start_rows

    ep_ids = np.unique(rows_ep)
    ep_len = np.array([step[rows_ep == e].max() + 1 for e in ep_ids])
    max_start = dict(zip(ep_ids, ep_len - 25 - 1))
    valid = np.nonzero(step <= np.array([max_start[e] for e in rows_ep]))[0]
    want = np.sort(valid[np.random.default_rng(42).choice(len(valid) - 1, size=30, replace=False)])
    np.testing.assert_array_equal(start_rows(rows_ep, step, 30, 42, 25), want)


def test_context_mismatch_is_refused():
    prec = P.Precision(torch.ones(5, 192), settings={"context": 3})
    with pytest.raises(ValueError, match="--context 1"):
        P.precision_cost(prec, info(ctx=1))


def test_cem_solver_calls_the_precision_cost(model):
    """stable_worldmodel's CEMSolver -> model.get_cost -> self.criterion: the installed one."""
    import gymnasium as gym
    import stable_worldmodel as swm
    from stable_worldmodel.solver import CEMSolver

    prec = P.Precision(torch.rand(5, 192) + 0.1)
    calls = []
    real = P.precision_cost

    def spy(*a, **kw):
        out = real(*a, **kw)
        calls.append(out.shape)
        return out

    P.install_precision(model, prec)
    P_cost = P.precision_cost
    try:
        P.precision_cost = spy  # install_precision's criterion looks the function up at call time
        solver = CEMSolver(model, batch_size=1, num_samples=8, n_steps=2, topk=2, device="cpu", seed=0)
        solver.configure(action_space=gym.spaces.Box(-1, 1, shape=(1, 2)), n_envs=1,
                         config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5))
        g = torch.Generator().manual_seed(0)
        obs = {"pixels": torch.randn(1, 1, 3, 56, 56, generator=g), "goal": torch.randn(1, 1, 3, 56, 56, generator=g),
               "action": torch.randn(1, 1, 10, generator=g)}
        out = solver.solve(obs)
    finally:
        P.precision_cost = P_cost
    assert calls == [(1, 8), (1, 8)] and out["actions"].shape == (1, 5, 10)


# ----------------------------------------------------------------------------- eval keys and summary


def test_eval_keys_and_summary(tmp_path):
    import eval_run
    from eval_summary import summarize

    from argparse import Namespace

    run = tmp_path / "run"
    (run / "precision").mkdir(parents=True)
    (run / "precision" / "static.pt").write_bytes(b"x")
    assert eval_run.resolve_precision(Namespace(precision=None, run=str(run))) is None
    assert eval_run.resolve_precision(Namespace(precision="static", run=str(run))) == (run / "precision" / "static.pt").resolve()
    with pytest.raises(SystemExit):
        eval_run.resolve_precision(Namespace(precision="head", run=str(run)))
    plan = {"plan/all/success": 0.6, "plan/all/n": 200}
    assert eval_run.precision_keys(plan) == {"plan/precision/all/success": 0.6, "plan/precision/all/n": 200}
    m = {}
    for p, v in (("plan/", 0.7), ("plan/precision/", 0.75)):
        for s, n in (("all", 200), ("must_move", 125), ("turn_needed", 48)):
            m[f"{p}{s}/success"], m[f"{p}{s}/n"] = v, n
    d = tmp_path / "eval" / "cube-sigreg-idm-s0"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"name": d.name, "arm": "cube-sigreg-idm", "seed": 0, "metrics": m}))
    md = summarize(tmp_path / "eval")
    assert "| cube-sigreg-idm-s0 | 70 [" in md and "| cube-sigreg-idm-s0 + precision | 75 [" in md
    assert "| plan/precision/all/success | 75.0 (n=1) |" in md


def test_precision_fit_cli_on_a_recording(smoke_cfg, tmp_path):
    """scripts/precision_fit.py end to end on a small Cube-like recording: the real data path
    (6-frame clips, the run's own held-out episodes for calibration)."""
    import subprocess

    from omegaconf import OmegaConf
    from test_eval import make_cube_like_h5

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
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/precision_fit.py"), "--run", str(run),
                          "--max-clips", "32", "--val-clips", "16", "--device", "cpu", "--plan-episodes", "3",
                          "--plan-seed", "7"],
                         capture_output=True, text=True, cwd=REPO_ROOT)
    assert res.returncode == 0, res.stderr[-3000:]
    js = json.loads((run / "precision" / "static.json").read_text())
    assert js["train_clips"] == 32 and 0 < js["val_clips"] <= 16 and js["checkpoint"] == "weights_epoch_1.pt"
    assert js["calibration_train"]["k5"]["ratio_pred_over_actual"] == pytest.approx(1.0, rel=1e-3)
    assert np.isfinite(js["calibration_val"]["k5"]["mean_z2"])
    # no leakage: fitted on training episodes only; held-out = exactly the eval's held-out episodes
    from jepa_research.data import load_dataset
    from jepa_research.evaluation import val_episodes

    held = set(val_episodes(load_dataset(cfg), cfg).tolist())
    assert set(js["heldout_episodes"]) == held and js["train_episodes"]
    assert not set(js["train_episodes"]) & held
    # ... and the episodes of the planner's start states (same sampling as run_planning) are kept out whole
    from jepa_research.cube_planning import planning_episodes

    plan = set(planning_episodes(h5, 3, 7).tolist())
    ex = js["excluded_planning"]
    assert (ex["plan_episodes"], ex["plan_seed"], set(ex["episodes"])) == (3, 7, plan)
    assert ex["sha256"] == P.episode_hash(plan) and not set(js["train_episodes"]) & plan
    assert set(js["train_episodes"]) == set(range(12)) - held - plan
    # eval_run accepts this file for the same planning episodes, refuses it for others it was fitted on
    import eval_run

    pt = run / "precision" / "static.pt"
    eval_run.check_precision_leak(pt, h5, 3, 7)  # no exit
    other = next(s for s in range(100) if set(planning_episodes(h5, 3, s).tolist()) & set(js["train_episodes"]))
    with pytest.raises(SystemExit, match="precision leak"):
        eval_run.check_precision_leak(pt, h5, 3, other)
    # nonsense combinations stop with a clear message
    for extra, msg in ((["--mode", "static", "--head-input", "pred"], "needs mode=head"),):
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/precision_fit.py"), "--run", str(run), *extra,
                            "--device", "cpu"], capture_output=True, text=True, cwd=REPO_ROOT)
        assert r.returncode != 0 and msg in r.stderr
    for extra, msg in ((["--precision-only"], "need --precision"),
                       (["--precision", "static", "--skip-planning"], "--skip-planning"),
                       (["--precision", "static", "--precision-penalty", "0.1"], "nll")):
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_run.py"), "--run", str(run), "--skip-probes",
                            "--skip-drift", "--device", "cpu", "--out", str(tmp_path / "eval"), *extra],
                           capture_output=True, text=True, cwd=REPO_ROOT)
        assert r.returncode != 0 and msg in r.stderr, r.stderr[-500:]
