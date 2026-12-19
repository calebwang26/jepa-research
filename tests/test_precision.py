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


@pytest.fixture
def cube_run(smoke_cfg, tmp_path):
    """(run, h5): an untrained tiny Cube-like run with weights_epoch_1.pt, and its recording."""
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
    return run, h5


def write_precision(run, h5, train, name="static", **change):
    """A precision file for this run's checkpoint and recording, as if fitted on episodes `train`."""
    prov = {"checkpoint_identity": P.checkpoint_identity(run / "checkpoints" / "weights_epoch_1.pt", 1),
            "recording": P.recording_identity(h5), "train_episodes": list(train),
            "train_episodes_sha256": P.episode_hash(train), **change}
    path = run / "precision" / f"{name}.pt"
    P.Precision(torch.ones(5, 192), settings={"context": 1},
                provenance={k: v for k, v in prov.items() if v is not None}).save(path)
    return path


@pytest.fixture
def eval_main(monkeypatch, tmp_path):
    """Runs scripts/eval_run.py's main() in this process with a stand-in for the simulator.
    call(run, *args) -> (metrics.json, the run_planning calls it made)."""
    import eval_run

    from jepa_research import cube_planning

    calls = []

    def fake_planning(policy, num_eval=200, seed=42, batch=25, **kw):
        calls.append({"policy": policy, "num_eval": num_eval, "seed": seed, "batch": batch, **kw})
        n = num_eval
        return {"row": np.arange(n), "episode": np.arange(n), "start_step": np.zeros(n, int), "seconds": 1.0,
                "success": np.ones(n, bool), "rel_yaw_deg": np.zeros(n), "goal_yaw_change_deg": np.full(n, 20.0),
                "move_cm": np.full(n, 10.0), "lifted_at_start": np.zeros(n, bool), "contact_at_start": np.zeros(n, bool)}

    monkeypatch.setattr(cube_planning, "run_planning", fake_planning)

    def call(run, *args):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["eval_run.py", "--run", str(run), "--skip-probes", "--skip-drift", "--device",
                                          "cpu", "--out", str(tmp_path / "eval"), "--plan-episodes", "3", *args])
        eval_run.main()
        return json.loads((tmp_path / "eval" / run.name / "metrics.json").read_text()), list(calls)

    call.calls = calls
    return call


def fit_and_plan_episodes(h5, n=3, seed=42):
    from jepa_research.cube_planning import planning_episodes

    plan = sorted(planning_episodes(h5, n, seed).tolist())
    return [e for e in range(12) if e not in plan], plan


def test_eval_run_refuses_a_leaky_or_unlisted_fit(cube_run, eval_main):
    """Fitted on a planning episode, on an empty list, on a list that does not match its hash, or
    with nothing recorded: eval_run stops before any planning."""
    run, h5 = cube_run
    ok, plan = fit_and_plan_episodes(h5)
    write_precision(run, h5, ok + plan[:1], "leaky")
    write_precision(run, h5, [], "empty")
    write_precision(run, h5, ok, "edited", train_episodes_sha256=P.episode_hash(ok[1:]))
    write_precision(run, h5, ok, "nohash", train_episodes_sha256=None)
    write_precision(run, h5, ok, "nolist", train_episodes=None)
    P.Precision(torch.ones(5, 192), settings={"context": 1}).save(run / "precision" / "unknown.pt")
    for name, msg in (("leaky", "precision leak"), ("empty", "empty set of fit episodes"), ("edited", "disagree"),
                      ("nohash", "disagree"), ("nolist", "disagree"), ("unknown", "no provenance")):
        with pytest.raises(SystemExit, match=msg):
            eval_main(run, "--precision", name)
        assert not eval_main.calls
    # the same refusals without the .json report next to the .pt: the .pt alone is enough
    for name, msg in (("leaky", "precision leak"), ("empty", "empty set"), ("edited", "does not match the hash"),
                      ("nohash", "no hash"), ("nolist", "lists no fit episodes")):
        (run / "precision" / f"{name}.json").unlink()
        with pytest.raises(SystemExit, match=msg):
            eval_main(run, "--precision", name)
        assert not eval_main.calls


def test_fit_refuses_when_no_training_episode_is_left(cube_run, monkeypatch):
    monkeypatch.setattr(P, "fit_data", lambda *a, **k: (fake_data(t=6), np.array([], int), np.arange(6), np.arange(6, 12)))
    with pytest.raises(RuntimeError, match="no training episodes left"):
        P.fit_precision(cube_run[0], device="cpu", log=None)


def test_eval_run_refuses_a_fit_from_another_checkpoint(cube_run, eval_main):
    """A fit at epoch 1 is refused once the run has an epoch 2 (or the same file name was rewritten),
    and accepted for the weights it was fitted on, wherever they are copied."""
    import shutil

    run, h5 = cube_run
    write_precision(run, h5, fit_and_plan_episodes(h5)[0])
    ck = run / "checkpoints"
    _, calls = eval_main(run, "--precision", "static")
    assert [c.get("precision") is not None for c in calls] == [False, True]
    state = torch.load(ck / "weights_epoch_1.pt", map_location="cpu", weights_only=False)
    changed = {k: (v + 1e-3 if v.is_floating_point() else v) for k, v in state.items()}
    torch.save(changed, ck / "weights_epoch_2.pt")
    with pytest.raises(SystemExit, match=r"epoch 1\).*weights_epoch_2.pt.*weights differ"):
        eval_main(run, "--precision", "static")
    assert not eval_main.calls
    eval_main(run, "--precision", "static", "--ckpt", str(ck / "weights_epoch_1.pt"))  # the fitted one: fine
    copy = run.parent / "copied" / run.name
    (run / "checkpoints" / "weights_epoch_2.pt").unlink()
    shutil.copytree(run, copy)
    eval_main(copy, "--precision", "static")
    torch.save(changed, ck / "weights_epoch_1.pt")  # same name and epoch, other weights
    with pytest.raises(SystemExit, match="weights differ"):
        eval_main(run, "--precision", "static")
    write_precision(run, h5, fit_and_plan_episodes(h5)[0], "nockpt", checkpoint_identity=None)
    with pytest.raises(SystemExit, match="does not record which checkpoint"):
        eval_main(run, "--precision", "nockpt")


def test_eval_run_refuses_a_fit_from_another_recording(cube_run, eval_main, tmp_path):
    """Episode ids only mean something in the recording they were read from (--h5)."""
    import shutil

    from test_eval import make_cube_like_h5

    run, h5 = cube_run
    write_precision(run, h5, fit_and_plan_episodes(h5)[0])
    # same shape and episode index, other content: size may tie, the sampled actions do not
    other = make_cube_like_h5(tmp_path / "other.h5", seed=1)
    with pytest.raises(SystemExit, match="different recording"):
        eval_main(run, "--precision", "static", "--h5", str(other))
    assert not eval_main.calls
    a, b = P.recording_identity(h5), P.recording_identity(other)
    assert a["index_sha256"] != b["index_sha256"]
    assert P.same_recording(a, {**a, "size": a["size"] + 1}) and P.same_recording(a, dict(a)) is None
    moved = tmp_path / "moved.h5"
    shutil.copy(h5, moved)
    _, calls = eval_main(run, "--precision", "static", "--h5", str(moved))  # the same recording elsewhere
    assert len(calls) == 2
    write_precision(run, h5, fit_and_plan_episodes(h5)[0], "norec", recording=None)
    with pytest.raises(SystemExit, match="does not record which recording"):
        eval_main(run, "--precision", "norec")


def test_precision_only_needs_clean_planning_on_the_same_settings(cube_run, eval_main, tmp_path):
    run, h5 = cube_run
    write_precision(run, h5, [e for e in range(12) if e not in set(fit_and_plan_episodes(h5)[1])
                              | set(fit_and_plan_episodes(h5, 3, 7)[1]) | set(fit_and_plan_episodes(h5, 2)[1])])
    only = ("--precision", "static", "--precision-only")
    with pytest.raises(SystemExit, match="no clean planning"):
        eval_main(run, *only)
    clean, calls = eval_main(run)
    assert len(calls) == 1 and calls[0].get("precision") is None and "precision" not in clean
    s = clean["plan_settings"]
    assert (s["num_eval"], s["seed"], s["seeding"], s["cem_seed"], s["batch"]) == (3, 42, "episode", None, 25)
    assert s["start_episodes_sha256"] == P.episode_hash(fit_and_plan_episodes(h5)[1])
    both, calls = eval_main(run, *only)  # same settings: only the precision pass runs, clean plan/* kept
    assert len(calls) == 1 and calls[0]["precision"] is not None
    assert (calls[0]["seeding"], calls[0]["cem_seed"], calls[0]["batch"]) == ("episode", None, 25)
    assert both["metrics"]["plan/all/success"] == clean["metrics"]["plan/all/success"]
    assert "plan/precision/all/success" in both["metrics"]
    assert both["precision"]["plan_settings"] == s and both["precision"]["protocol"] == P.PRECISION_PROTOCOL
    for extra, field in ((("--plan-episodes", "2"), "num_eval"), (("--plan-seed", "7"), "seed"),
                         (("--plan-batch", "10"), "batch"), (("--plan-seeding", "batch"), "seeding"),
                         (("--cem-seed", "1"), "cem_seed"), (("--plan-extra", "2"), "extra"),
                         (("--cem-iters", "5"), "solver")):
        with pytest.raises(SystemExit, match=rf"scored on other settings.*{field} "):
            eval_main(run, *only, *extra)
        assert not eval_main.calls
    # clean planning redone on other settings: the old precision scores no longer belong next to it
    redone, _ = eval_main(run, "--plan-seed", "7")
    assert "precision" not in redone and not any(k.startswith("plan/precision/") for k in redone["metrics"])
    # results from before the settings were recorded cannot be checked
    mj = tmp_path / "eval" / run.name / "metrics.json"
    mj.write_text(json.dumps({k: v for k, v in redone.items() if k != "plan_settings"}))
    with pytest.raises(SystemExit, match="records its settings"):
        eval_main(run, *only, "--plan-seed", "7")


def test_precision_with_a_published_model_is_refused():
    import eval_run

    from argparse import Namespace

    with pytest.raises(SystemExit, match="use --run, not --hf"):
        eval_run.check_precision_args(Namespace(precision="x.pt", skip_planning=False, hf="quentinll/lewm-cube",
                                                precision_penalty=0.0, precision_mode="weighted"))


def test_collect_passes_the_fovea_centres(model):
    """I07 runs: their encoder needs every frame's crop centre."""
    batch = next(iter(fake_data(n_train=4, batch_size=4, t=6).train))
    batch["fovea_xy"] = torch.rand(4, 6, 2)
    seen, encode = [], model.encode

    def spy(info):
        seen.append(info.pop("fovea_xy"))
        return encode(info)

    model.encode = spy
    P.collect(model, [batch], 1, 5, 3, 56, "cpu")
    assert torch.equal(seen[0], batch["fovea_xy"])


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
    (d / "metrics.json").write_text(json.dumps({"name": d.name, "arm": "cube-sigreg-idm", "seed": 0, "metrics": m,
                                                  "plan_seeding": {"seeding": "episode"}}))  # scored with per-episode seeds: no dagger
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
    ck = run / "checkpoints" / "weights_epoch_1.pt"
    prov = P.Precision.load(pt).provenance  # what the eval trusts: the .json shows the same
    assert all(js[k] == prov[k] for k in prov) and js["train_episodes_sha256"] == P.episode_hash(js["train_episodes"])
    assert prov["checkpoint_identity"]["sha256"] == P.file_sha256(ck) and prov["checkpoint_identity"]["epoch"] == 1
    assert prov["checkpoint_identity"]["run"] == run.name and prov["recording"] == P.recording_identity(h5)
    eval_run.check_precision_file(pt, h5, ck, 3, 7)  # no exit
    other = next(s for s in range(100) if set(planning_episodes(h5, 3, s).tolist()) & set(js["train_episodes"]))
    with pytest.raises(SystemExit, match="precision leak"):
        eval_run.check_precision_file(pt, h5, ck, 3, other)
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


def test_fit_plan_extra_keeps_the_dev_rows_episodes_out(smoke_cfg, tmp_path):
    """precision_fit.py --plan-extra: a fit without it can share episodes with the extra rows and is then
    refused on a pass that scores them; a fit with it is accepted."""
    import eval_run
    from omegaconf import OmegaConf
    from test_eval import make_cube_like_h5

    from jepa_research.cube_planning import planning_episodes

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import precision_fit

    h5 = make_cube_like_h5(tmp_path / "c.h5", n_eps=30)
    cfg = smoke_cfg(f"data.dataset.name={h5}", "data.dataset.frameskip=3", "img_size=32",
                    "data.dataset.keys_to_load=[pixels,action,observation]",
                    "data.dataset.keys_to_cache=[action,observation]")
    run = tmp_path / "run"
    tr = Trainer(cfg, run_dir=run)
    tr.epoch = 1
    tr.save()
    OmegaConf.save(cfg, run / "config.yaml")
    base, both = set(planning_episodes(h5, 3, 42).tolist()), set(planning_episodes(h5, 3, 42, extra=6).tolist())
    assert both > base
    seen = {}
    for extra in (0, 6):
        out = tmp_path / f"x{extra}.pt"
        precision_fit.main(["--run", str(run), "--max-clips", "400", "--val-clips", "8", "--device", "cpu",
                            "--plan-episodes", "3", "--plan-extra", str(extra), "--out", str(out)])
        seen[extra] = set(P.Precision.load(out).provenance["train_episodes"])
    assert seen[0] & (both - base) and not seen[6] & both
    ckpt = run / "checkpoints" / "weights_epoch_1.pt"
    eval_run.check_precision_file(tmp_path / "x0.pt", h5, ckpt, 3, 42)  # fine when only the first rows are scored
    with pytest.raises(SystemExit, match="episode"):
        eval_run.check_precision_file(tmp_path / "x0.pt", h5, ckpt, 3, 42, 6)
    eval_run.check_precision_file(tmp_path / "x6.pt", h5, ckpt, 3, 42, 6)
