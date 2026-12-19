"""I14 snap-back: clean-ups of imagined notes for a frozen model (jepa_research.snapback)."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research import evaluation as ev
from jepa_research import snapback as sb
from jepa_research.lewm import REPO_ROOT
from jepa_research.train import Trainer

sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

D = 6


def bank_and_queries(seed=0):
    g = torch.Generator().manual_seed(seed)
    bank = torch.randn(200, D, generator=g)
    z = bank[:20] + 0.5 * torch.randn(20, D, generator=g)  # real notes, knocked off
    return bank, z


# ----------------------------------------------------------------------------- the clean-ups


def test_knn_matches_brute_force_and_chunking():
    bank, z = bank_and_queries()
    mean, dist = sb.knn(z, bank, 5)
    d = torch.cdist(z, bank)
    val, idx = torch.topk(d, 5, largest=False)
    torch.testing.assert_close(mean, bank[idx].mean(1))
    torch.testing.assert_close(dist, val.mean(1), rtol=1e-4, atol=1e-4)
    mean2, dist2 = sb.knn(z, bank, 5, chunk_elems=3 * len(bank))  # 3 rows at a time
    torch.testing.assert_close(mean2, mean)
    torch.testing.assert_close(dist2, dist)
    mc, dc = sb.knn(z, bank, 5, metric="cosine")
    sim = torch.nn.functional.normalize(z, dim=-1) @ torch.nn.functional.normalize(bank, dim=-1).T
    torch.testing.assert_close(mc, bank[torch.topk(sim, 5).indices].mean(1))
    assert (dc >= -1e-6).all() and (dc <= 2).all()


def test_knn_snap_pulls_toward_the_bank_and_alpha0_is_identity():
    bank, z = bank_and_queries()
    snap = sb.KnnSnap(bank, alpha=0.5, k=1)
    out = snap(z)
    assert (snap.bank_dist(out) < snap.bank_dist(z)).all()
    nearest = bank[torch.cdist(z, bank).argmin(1)]
    torch.testing.assert_close(out, 0.5 * z + 0.5 * nearest)
    snap.alpha = 1.0
    torch.testing.assert_close(snap(z), nearest)  # alpha 1, k 1: snapped onto the nearest real note
    snap.alpha = 0.0
    assert snap(z) is z


def test_untrained_dae_and_resid_are_identity_and_shapes():
    bank, z = bank_and_queries()
    dae = sb.DaeSnap(bank, alpha=1.0, hidden=16)
    torch.testing.assert_close(dae(z), z)  # zero-initialised last layer
    res = sb.ResidSnap(bank, alpha=1.0, hidden=16, act_dim=4)
    emb, act = torch.randn(20, 3, D), torch.randn(20, 3, 4)
    torch.testing.assert_close(res(z, emb, act), z)
    assert res.features(z, emb, act).shape == (20, 2 * D + 4)
    with torch.no_grad():
        res.net[-1].bias.fill_(1.0)
    assert res(z, emb, act).shape == z.shape and not torch.allclose(res(z, emb, act), z)
    with pytest.raises(ValueError, match="needs the history"):
        res(z)


def test_fit_dae_denoises_and_save_load_roundtrip(tmp_path):
    g = torch.Generator().manual_seed(0)
    basis = torch.randn(2, D, generator=g)
    bank = torch.randn(2000, 2, generator=g) @ basis  # real notes on a 2-d plane inside 6-d
    snap, rep = sb.fit_dae(bank, alpha=0.5, hidden=64, epochs=40, batch=256, lr=3e-3, log=lambda s: None)
    assert rep["val_mse_denoised_sigma0.4"] < 0.5 * rep["val_mse_noisy_sigma0.4"]
    assert len(snap.bank) == 2000  # the bank kept is all real notes
    path = sb.save(snap, tmp_path / "dae.pt", {"note": "x"})
    back = sb.load(path)
    torch.testing.assert_close(back(bank[:10] + 0.1), snap(bank[:10] + 0.1))
    assert json.loads(path.with_suffix(".json").read_text())["kind"] == "dae"
    assert sb.load(path, alpha=0.0)(bank[:3]) is not None and sb.load(path, alpha=0.2).alpha == 0.2


def test_fit_resid_learns_a_systematic_error():
    g = torch.Generator().manual_seed(0)
    bank = torch.randn(100, D, generator=g)
    X = torch.randn(4000, 2 * D + 3, generator=g)
    W = torch.randn(2 * D + 3, D, generator=g) * 0.3
    Y = X @ W + 0.5  # the predictor's mistake: a function of what it saw
    snap = sb.ResidSnap(bank, 1.0, hidden=64, act_dim=3)
    r = sb.fit_resid(snap, X, Y, epochs=30, batch=256, lr=3e-3, log=lambda s: None)
    assert r["val_err_sq_after"] < 0.1 * r["val_err_sq_before"]


def test_names():
    snap = sb.KnnSnap(torch.zeros(3, D), alpha=0.3)
    assert sb.tag(snap) == "snapknn30" and sb.tag(snap, every=2) == "snapknn30e2"
    assert str(sb.resolve("dae", "/r")) == "/r/snapback/dae.pt"
    assert str(sb.resolve("/x/y.pt", None)) == "/x/y.pt"
    with pytest.raises(ValueError):
        sb.resolve("pca", "/r")
    from eval_summary import derived_label

    assert derived_label("snapknn30") == "snap-back knn α=0.30"
    assert derived_label("snapresid100e2") == "snap-back resid α=1.00, every 2 steps"
    assert derived_label("sleep") == "idm + sleep"
    k1 = sb.KnnSnap(torch.zeros(3, D), alpha=0.3, k=1, metric="cosine")
    assert sb.tag(k1, every=2) == "snapknn30k1cose2"
    assert derived_label("snapknn30k1cose2") == "snap-back knn α=0.30, k=1, cosine, every 2 steps"
    assert derived_label("snapdae50k4") == "snap-back dae α=0.50, k=4"


def test_resid_pairs_start_from_one_note_like_the_planner(smoke_cfg, fake):
    """start=1: the rollout LeWM's planner does from the current frame only; start=history: our open loop."""
    model = tiny_model(smoke_cfg, fake)
    H, k, B = 3, 4, 2
    g = torch.Generator().manual_seed(0)
    pixels, actions = torch.randn(B, H + k, 3, 56, 56, generator=g), torch.randn(B, H + k, 10, generator=g)
    with torch.no_grad():
        for p in (*model.predictor.parameters(), *model.action_encoder.parameters()):
            p.add_(0.05 * torch.randn(p.shape, generator=g))  # a fresh predictor ignores its context
        info = model.encode({"pixels": pixels, "action": actions})
        emb, act = info["emb"], info["act_emb"]
        preds = lambda x: x[:, :D_NOTE].reshape(k, B, D_NOTE).transpose(0, 1)  # noqa: E731
        D_NOTE = emb.shape[-1]
        x3, y3 = sb.resid_pairs(model, emb, act, H, k)
        torch.testing.assert_close(preds(x3), ev.open_loop(model, emb, act, H, k).float())
        x1, y1 = sb.resid_pairs(model, emb, act, H, k, start=1)
        first = H - 1  # the one real frame
        plan = model.rollout({"pixels": pixels[:, None, first : first + 1].clone()},
                             actions[:, None, first : first + k].clone(), history_size=H)["predicted_emb"][:, 0]
        torch.testing.assert_close(preds(x1), plan[:, 1:].float(), rtol=1e-4, atol=1e-4)
    assert not torch.allclose(x1[:, :D_NOTE], x3[:, :D_NOTE])
    torch.testing.assert_close(x1[:, :D_NOTE] + y1, x3[:, :D_NOTE] + y3)  # same real frames as targets
    with pytest.raises(ValueError, match="start must be"):
        sb.resid_pairs(model, emb, act, H, k, start=0)


# ----------------------------------------------------------------------------- what a score may be trusted with


def good_record(tmp_path):
    return sb.save(sb.KnnSnap(torch.zeros(3, D), 0.3), tmp_path / "fit" / "knn.pt",
                   {"checkpoint": "/c.pt", "checkpoint_sha256": "w", "fit_episodes": [1, 2], "recording": {"path": "/a.h5", "index_sha256": "x"}})


def test_fit_record_is_required_complete_and_the_fits_own(tmp_path):
    path = good_record(tmp_path)
    rec = sb.read_fit_record(path)
    assert rec["fit_episodes"] == [1, 2]
    js = path.with_suffix(".json")
    for key in ("checkpoint", "checkpoint_sha256", "fit_episodes", "recording", "pt_sha256"):
        for broken in ({k: v for k, v in rec.items() if k != key}, {**rec, key: type(rec[key])()}):  # missing, empty
            js.write_text(json.dumps(broken))
            with pytest.raises(ValueError, match=f"lacks {key}"):
                sb.read_fit_record(path)
    js.write_text(json.dumps({**rec, "pt_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="belongs to another fit"):
        sb.read_fit_record(path)
    js.unlink()
    with pytest.raises(ValueError, match="no fit record"):
        sb.read_fit_record(path)


def test_recording_identity_survives_copies_and_tells_recordings_apart(tmp_path):
    import shutil

    from test_eval import make_cube_like_h5

    a = make_cube_like_h5(tmp_path / "a.h5")
    other = make_cube_like_h5(tmp_path / "b.h5", seed=1)  # same number and length of episodes
    shutil.copy(a, tmp_path / "copy.h5")
    ia, ic, ib = (sb.recording_identity(p) for p in (a, tmp_path / "copy.h5", other))
    assert ia["index_sha256"] == ic["index_sha256"] != ib["index_sha256"]
    assert ia["size"] == a.stat().st_size and ia["path"] == str(a.resolve()) and ia["n_episodes"] == 12
    sb.check_recording({"recording": ia}, ic)
    with pytest.raises(ValueError, match="another recording"):
        sb.check_recording({"recording": ia}, ib)


def eval_result(**over):
    r = {"checkpoint": "/c.pt", "drift_clips": 16, "state_drift_episodes": [3, 4],
         "metrics": {"drift/k1/model": 0.2, "drift/k2/model": 0.3, "drift/k1/copy_last": 0.5,
                     "pdrift/k1/pos_cm/reader": 1.0, "plan/all/success": 0.8}}
    return {**r, **over}


def test_comparison_refuses_anything_but_like_with_like():
    plain = eval_result()
    m = plain["metrics"]
    assert sb.comparison_problems(plain, eval_result(), [1, 2], [1, 2]) == []
    assert sb.comparison_problems(plain, eval_result(), None, [1, 2]) == []  # the plain eval has no planning
    bad = lambda snap, *rows, src=plain: "; ".join(sb.comparison_problems(src, snap, *rows))  # noqa: E731
    assert "checkpoint" in bad(eval_result(checkpoint="/d.pt"))
    assert "planning episodes" in bad(eval_result(), [1, 2], [1, 3])
    assert "drift horizons: 2 vs 1" in bad(eval_result(metrics={"drift/k1/model": 0.2}))
    assert "drift_clips: 16 vs 8" in bad(eval_result(drift_clips=8))
    assert "state_drift_episodes" in bad(eval_result(state_drift_episodes=[3, 5]))
    # an old plain eval without recorded settings: numbers that cannot depend on the predictor give it away
    assert "drift clips: drift/k1/copy_last" in bad(eval_result(metrics={**m, "drift/k1/copy_last": 0.52}))
    assert "pos_cm/reader" in bad(eval_result(metrics={**m, "pdrift/k1/pos_cm/reader": 1.1}))
    assert bad(eval_result(metrics={**m, "drift/k1/model": 0.1})) == ""  # this is what snap-back may change
    seeding = lambda s: {"plan_seeding": {"seeding": s, "cem_seed": None, "solver_overrides": {}}}  # noqa: E731
    assert "seeding episode vs batch" in bad(eval_result(**seeding("batch")), src=eval_result(**seeding("episode")))
    no_overrides = {"plan_seeding": {"seeding": "episode", "cem_seed": None}}
    assert bad(eval_result(**seeding("episode")), src=eval_result(**no_overrides)) == ""
    # planning settings as eval_run records them: content decides, not where copies live or the batch size
    ps = lambda **o: {"plan_settings": {"seeding": "episode", "batch": 25, "checkpoint": "/a", "recording": "/r",  # noqa: E731
                                        "checkpoint_sha256": "w", "num_eval": 200, **o}}
    moved = eval_result(checkpoint="/copy/c.pt", **ps(batch=50, checkpoint="/b", recording="/q"))
    assert bad(moved, src=eval_result(**ps())) == ""
    for k, v in (("checkpoint_sha256", "x"), ("num_eval", 100), ("start_episodes_sha256", "y"), ("seeding", "batch")):
        assert f"plan_settings: {k}" in bad(eval_result(**ps(**{k: v})), src=eval_result(**ps()))
    for part in sb.SETTINGS:
        assert part in bad(eval_result(**{part: {"clips": 8}}), src=eval_result(**{part: {"clips": 16}}))
    assert "itself used snap-back" in bad(eval_result(), src=eval_result(snapback={}))


def test_summary_gives_no_verdict_on_a_mismatch_and_leaves_sleep_tables_alone():
    from eval_summary import derived_runs, snap_line

    good = {**eval_result(), "metrics": {**eval_result()["metrics"], "pdrift/k1/pos_self_cm/model": 1.0}}
    assert "ok by the drift rule" in snap_line(good, good)
    line = snap_line(good, {**good, "drift_clips": 8})
    assert "**CHECK FAILED**, no verdict" in line and "ok by" not in line
    m = {"drift/k1/model": 0.1, "drift/k5/model": 0.2, "drift/k10/model": 0.3}
    run = lambda name: {"name": name, "metrics": m, "checkpoint": "/c.pt"}  # noqa: E731
    table = lambda *kids: "\n".join(derived_runs({n: [run(n)] for n in ("idm-s0", *kids)}))  # noqa: E731
    sleep, snap = table("idm-s0-sleep", "idm-s0-nap"), table("idm-s0-sleep", "idm-s0-snapknn30")
    assert "| drift/k10/model |" in sleep and "drift/k1/" not in sleep and "drift/k5/" not in sleep
    assert "| drift/k1/model |" in snap and "| drift/k5/model |" in snap


# ----------------------------------------------------------------------------- the hook


class Counter:
    """A clean-up that records its calls and adds 1."""

    def __init__(self):
        self.calls = []

    def __call__(self, z, emb, act_emb):
        self.calls.append((z.shape, emb.shape, act_emb.shape))
        return z + 1


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(D, D)

    def predict(self, emb, act_emb):
        return self.lin(emb) + act_emb.mean(-1, keepdim=True)


def test_hook_runs_once_per_imagined_step_and_detaches():
    model = FakeModel()
    emb, act = torch.randn(2, 8, D), torch.randn(2, 8, 4)
    plain = ev.open_loop(model, emb, act, 3, 5)
    keys = set(model.state_dict())
    fn = Counter()
    hook = sb.attach(model, fn)
    snapped = ev.open_loop(model, emb, act, 3, 5)
    assert len(fn.calls) == hook.calls == hook.steps == 5
    assert fn.calls[0] == ((2, D), (2, 3, D), (2, 3, 4))
    assert set(model.state_dict()) == keys  # nothing registered on the model
    assert not torch.allclose(snapped, plain)
    # step 1 is the predictor's guess + 1; step 2 starts from that cleaned note
    torch.testing.assert_close(snapped[:, 0], plain[:, 0] + 1)
    sb.detach(model)
    torch.testing.assert_close(ev.open_loop(model, emb, act, 3, 5), plain)  # off: unchanged
    hook.enabled = False


def test_hook_with_alpha0_or_disabled_changes_nothing():
    model = FakeModel()
    emb, act = torch.randn(2, 8, D), torch.randn(2, 8, 4)
    plain = ev.open_loop(model, emb, act, 3, 5)
    sb.attach(model, sb.KnnSnap(torch.randn(50, D), alpha=0.0))
    torch.testing.assert_close(ev.open_loop(model, emb, act, 3, 5), plain, rtol=0, atol=0)
    hook = sb.attach(model, Counter())
    hook.enabled = False
    torch.testing.assert_close(ev.open_loop(model, emb, act, 3, 5), plain, rtol=0, atol=0)
    assert hook.steps == 0


def test_hook_every_n_steps_restarts_with_each_rollout():
    model = FakeModel()
    emb, act = torch.randn(2, 8, D), torch.randn(2, 8, 4)
    fn = Counter()
    hook = sb.attach(model, fn, every=2)
    ev.open_loop(model, emb, act, 3, 5)  # steps 1..5: cleaned at 2 and 4
    assert len(fn.calls) == 2 and hook.steps == 5
    ev.open_loop(model, emb + 1, act, 3, 3)  # a new rollout: counting restarts, cleaned at 2
    assert len(fn.calls) == 3


def tiny_model(smoke_cfg, fake):
    return Trainer(smoke_cfg(), data=fake()).model.eval()


def test_hook_reaches_every_step_of_lewms_planner_rollout(smoke_cfg, fake):
    """LeWM's rollout (what the CEM solver calls through get_cost) predicts n_steps + 1 times;
    each goes through the clean-up, and the result equals cleaning up our open loop."""
    model = tiny_model(smoke_cfg, fake)
    H, steps, B = 3, 4, 2
    g = torch.Generator().manual_seed(0)
    pixels = torch.randn(B, 1, H, 3, 56, 56, generator=g)
    actions = torch.randn(B, 1, H + steps, 10, generator=g)
    fn = Counter()
    sb.attach(model, fn)
    with torch.no_grad():
        ref = model.rollout({"pixels": pixels.clone()}, actions.clone(), history_size=H)["predicted_emb"][:, 0]
        assert len(fn.calls) == steps + 1
        info = model.encode({"pixels": pixels[:, 0], "action": actions[:, 0]})
        ours = ev.open_loop(model, info["emb"], info["act_emb"], H, steps + 1)
    torch.testing.assert_close(ours, ref[:, H:])


def test_plan_stats_compare_with_and_without_snapback(smoke_cfg, fake):
    model = tiny_model(smoke_cfg, fake)
    B, S, T = 1, 12, 4
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():  # a fresh predictor ignores actions (zero-init conditioning): give it some
        for p in (*model.predictor.parameters(), *model.action_encoder.parameters()):
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    info = {"pixels": torch.randn(B, S, 1, 3, 56, 56, generator=g), "goal": torch.randn(B, S, 1, 3, 56, 56, generator=g),
            "action": torch.randn(B, S, 1, 10, generator=g)}
    cands = torch.randn(B, S, T, 10, generator=g)
    with torch.no_grad():
        bank = model.encode({"pixels": torch.randn(40, 1, 3, 56, 56, generator=g)})["emb"][:, 0]
    for alpha in (0.0, 0.8):
        snap = sb.KnnSnap(bank, alpha=alpha, k=3)
        stats = sb.PlanStats(model, sb.attach(model, snap), ref_every=1, topk=4)
        with torch.no_grad():
            cost = model.get_cost(dict(info), cands)
            model.get_cost(dict(info), cands)
            few = {k: v[:, :3] for k, v in info.items()}  # the planner audit's three plans: scored, not recorded
            torch.testing.assert_close(model.get_cost(few, cands[:, :3]), cost[:, :3], rtol=1e-4, atol=1e-5)
        assert cost.shape == (B, S)
        r = stats.result()
        assert r["snapdiag/plan/cost_calls"] == 2 and r["snapdiag/plan/ref_calls"] == 2
        assert 0 <= r["snapdiag/plan/elite_overlap"] <= 1 and r["snapdiag/plan/ms_per_cost_call"] > 0
        if alpha == 0:
            assert r["snapdiag/plan/elite_overlap"] == 1 and r["snapdiag/plan/cand_spread_ratio"] == pytest.approx(1)
        else:  # pulled toward 40 real notes: candidates' final notes closer together
            assert r["snapdiag/plan/cand_spread_ratio"] < 1
        del model.__dict__["get_cost"]


# ----------------------------------------------------------------------------- fit + eval, end to end on CPU


def test_fit_and_eval_end_to_end(smoke_cfg, tmp_path):
    from test_eval import make_cube_like_h5

    import snapback_fit

    h5 = make_cube_like_h5(tmp_path / "cube_like.h5")
    cfg = smoke_cfg(f"data.dataset.name={h5}", "data.dataset.frameskip=3", "img_size=32",
                    "data.dataset.keys_to_load=[pixels,action,observation]",
                    "data.dataset.keys_to_cache=[action,observation]", "data.train_split=0.5",
                    "run_name=cube-sigreg-idm-s2")
    run = tmp_path / "cube-sigreg-idm-s2"
    tr = Trainer(cfg, run_dir=run)
    tr.epoch = 1
    tr.save()
    OmegaConf.save(cfg, run / "config.yaml")
    common = ["--run", str(run), "--device", "cpu", "--bank-size", "60", "--stride", "3", "--plan-episodes", "2",
              "--plan-extra", "2"]
    mlp = ["--epochs", "2", "--batch", "32", "--hidden", "16"]
    with pytest.raises(SystemExit):  # knn trains nothing
        snapback_fit.main([*common, "--kind", "knn", *mlp])
    with pytest.raises(SystemExit):  # resid-only options
        snapback_fit.main([*common, "--kind", "dae", "--resid-k", "2"])
    for kind in sb.KINDS:
        extra = {"knn": [], "dae": mlp,
                 "resid": [*mlp, "--resid-k", "2", "--resid-clips", "12", "--clip-batch", "4", "--resid-rounds", "2"]}[kind]
        path = snapback_fit.main([*common, "--kind", kind, *extra])
        assert path == run / "snapback" / f"{kind}.pt"
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["bank_size"] == 60 and meta["kind"] == kind
        # no leakage: fitted on training episodes only, never a held-out (probe/drift) or planning episode
        from jepa_research.cube_planning import planning_episodes
        from jepa_research.data import load_dataset

        val = set(int(e) for e in ev.val_episodes(load_dataset(cfg), cfg))
        plan = set(int(e) for e in planning_episodes(h5, 2, 42, extra=2))
        extra = plan - set(int(e) for e in planning_episodes(h5, 2, 42))  # the dev split's episodes
        fit = set(meta["fit_episodes"])
        assert fit and plan - val and not fit & val and not fit & plan, kind

    out = tmp_path / "eval"
    base = [sys.executable, str(REPO_ROOT / "scripts/eval_run.py"), "--run", str(run), "--out", str(out),
            "--plan-episodes", "2", "--plan-extra", "2", "--probe-episodes", "4", "--probe-stride", "3", "--probe-readers", "none",
            "--drift-clips", "16", "--drift-k", "3", "--drift-batch", "8", "--device", "cpu"]

    def ev_run(*extra):
        res = subprocess.run([*base, "--skip-planning", *extra], capture_output=True, text=True, cwd=REPO_ROOT)
        assert res.returncode == 0, res.stderr[-3000:]

    def ev_fails(*extra, match, plans=False):
        """plans: this call would go on to plan (no simulator here: it must be refused before that)."""
        res = subprocess.run([*base, *([] if plans else ["--skip-planning"]), *extra], capture_output=True, text=True,
                             cwd=REPO_ROOT)
        assert res.returncode != 0 and match in res.stderr, res.stderr[-2000:]

    ev_fails("--snap-alpha", "0.3", match="need --snapback")
    ev_fails("--snapback", "knn", "--snap-alpha", "1.5", match="> 1")
    ev_fails("--snapback", "knn", "--snap-every", "0", match="--snap-every must be")
    ev_fails("--snapback", "knn", "--skip-drift", match="nothing to measure")
    ev_fails("--snapback", "pca", match="must be one of")
    ev_fails("--snapback", "knn", "--precision", "static", match="score them separately", plans=True)
    refit = json.loads((run / "snapback" / "knn.json").read_text())
    (tmp_path / "w.json").write_text(json.dumps({**refit, "checkpoint_sha256": "0" * 64}))
    (tmp_path / "w.pt").write_bytes((run / "snapback" / "knn.pt").read_bytes())
    ev_fails("--snapback", str(tmp_path / "w.pt"), match="but this eval scores")
    import shutil

    # a .pt without its .json: nothing says what it was fitted on, so no score is written
    shutil.copy(run / "snapback" / "knn.pt", tmp_path / "leaky.pt")
    leaky_args = ("--snapback", str(tmp_path / "leaky.pt"), "--name", "x-snapknn30")
    ev_fails(*leaky_args, match="no fit record")
    good = json.loads((run / "snapback" / "knn.json").read_text())
    (tmp_path / "leaky.json").write_text(json.dumps({k: v for k, v in good.items() if k != "fit_episodes"}))
    ev_fails(*leaky_args, match="lacks fit_episodes")
    # a clean-up fitted on an episode this eval scores: held out (probes, drift), or a planning start,
    # whether this call plans or leaves that to another one
    assert extra - val
    for ep, plans in ((min(val - plan or val), False), (min(plan - extra - val), True), (min(plan - extra - val), False),
                      (min(extra - val), True)):
        (tmp_path / "leaky.json").write_text(json.dumps({**good, "fit_episodes": sorted({*good["fit_episodes"], ep})}))
        ev_fails(*leaky_args, match="fitted on 1 episodes this eval scores", plans=plans)
    assert not (out / "x-snapknn30" / "metrics.json").exists()
    # fitted on another recording (same number and length of episodes, other content)
    other = make_cube_like_h5(tmp_path / "other.h5", seed=1)
    ev_fails("--snapback", "knn", "--h5", str(other), match="fitted on another recording")
    assert good["recording"]["path"] == str(h5.resolve()) and good["recording"]["size"] == h5.stat().st_size

    ev_run()
    ev_run("--snapback", "knn", "--snap-alpha", "0")
    ev_run("--snapback", "knn")
    ev_run("--snapback", "resid", "--snap-every", "2")
    ev_run("--snapback", str(run / "snapback" / "dae.pt"))
    load = lambda name: json.loads((out / name / "metrics.json").read_text())  # noqa: E731
    plain, zero = load("cube-sigreg-idm-s2"), load("cube-sigreg-idm-s2-snapknn0")
    assert not any(k.startswith("snapdiag/") for k in plain["metrics"])  # off by default
    assert "snapback" not in plain and (plain["arm"], plain["seed"]) == ("cube-sigreg-idm", 2)
    for k, v in plain["metrics"].items():  # alpha 0 = the plain run, number for number
        assert zero["metrics"][k] == pytest.approx(v, rel=1e-6, abs=1e-9), k
    knn = load("cube-sigreg-idm-s2-snapknn30")
    assert (knn["arm"], knn["seed"]) == ("cube-sigreg-idm-s2-snapknn30", None)  # not pooled as a seed
    assert knn["snapback"]["kind"] == "knn" and knn["snapback"]["alpha"] == 0.3
    assert knn["metrics"]["drift/k3/model"] != plain["metrics"]["drift/k3/model"]
    for k in ("health/effective_rank", "pdrift/k3/pos_cm/reader"):  # encoder untouched: readers equal
        assert knn["metrics"][k] == pytest.approx(plain["metrics"][k], rel=1e-6), k
    m = knn["metrics"]
    assert m["snapdiag/drift/k3/bank_dist_snap"] < m["snapdiag/drift/k3/bank_dist_raw"]
    assert {"snapdiag/drift/k1/spread_real", "snapdiag/drift/k3/bank_dist_real"} <= set(m)
    assert load("cube-sigreg-idm-s2-snapresid100e2")["snapback"]["every"] == 2
    assert load("cube-sigreg-idm-s2-snapdae50")["metrics"]["drift/k1/model"] >= 0

    from eval_summary import summarize

    md = summarize(out)
    assert "## Runs derived from cube-sigreg-idm-s2 (" in md and "snap-back: same weights, imagined notes cleaned up)" in md
    assert "snap-back knn α=0.30 (seed 2)" in md and "snap-back resid α=1.00, every 2 steps (seed 2)" in md
    assert "cube-sigreg-idm-s2-snapknn30: all" in md and "equal cube-sigreg-idm-s2's" in md
    assert "| snapdiag/drift/k1/bank_dist_raw |" in md
    assert "drift rule vs the plain eval:" in md
    assert knn["snapback"]["vs_source"]["source"] == "cube-sigreg-idm-s2"
    assert knn["snapback"]["vs_source"]["same_checkpoint"] is True
    assert zero["snapback"]["vs_source"]["verdict"].startswith("ok by the drift rule")  # alpha 0: nothing changes

    # one folder = one set of settings. Same settings: a later call merges and keeps the rest
    knn_dir = out / "cube-sigreg-idm-s2-snapknn30"
    ev_run("--snapback", "knn", "--skip-probes")
    again = load(knn_dir.name)["metrics"]
    assert "health/effective_rank" in again and again["drift/k3/model"] == pytest.approx(m["drift/k3/model"], rel=1e-6)
    before = (knn_dir / "metrics.json").read_bytes()
    ev_run("--snapback", "knn", "--snap-k", "1")  # other settings: their own folder
    assert load("cube-sigreg-idm-s2-snapknn30k1")["snapback"]["settings"]["k"] == 1
    same = ("--name", knn_dir.name)
    ev_fails("--snapback", "knn", "--snap-k", "1", *same, match="k 8 there, 1 now")
    ev_fails("--snapback", "knn", "--snap-alpha", "0.301", match="alpha 0.3 there, 0.301 now")  # same name, rounded
    ev_fails("--snapback", "knn", "--drift-clips", "8", match="drift_settings: clips 16 vs 8")
    ev_fails(*same, match="holds a snap-back eval")  # an eval without snap-back must not mix in either
    ev_fails("--snapback", "knn", "--name", "cube-sigreg-idm-s2", match="where the eval without snap-back belongs")
    snapback_fit.main([*common, "--kind", "knn", "--seed", "1", "--out", str(tmp_path / "refit.pt")])
    ev_fails("--snapback", str(tmp_path / "refit.pt"), match="fit_sha256")  # another fit, same knobs
    assert (knn_dir / "metrics.json").read_bytes() == before

    # plain vs snap-back: refused, with nothing written, unless both score the same thing
    new = ("--snapback", "knn", "--snap-alpha", "0.2")
    gone = out / "cube-sigreg-idm-s2-snapknn20" / "metrics.json"
    ev_fails(*new, "--drift-k", "2", match="drift_settings: k 3 vs 2")
    ev_fails(*new, "--probe-stride", "4", match="drift_settings: probe_stride 3 vs 4")
    pdir = out / "cube-sigreg-idm-s2"
    saved = (pdir / "metrics.json").read_text()
    old_plain = {k: v for k, v in json.loads(saved).items() if k != "drift_settings"}  # as evals made before this PR
    (pdir / "metrics.json").write_text(json.dumps(old_plain))
    ev_fails(*new, "--drift-k", "2", match="drift horizons: 3 vs 2")
    (pdir / "metrics.json").write_text(json.dumps({**old_plain, "checkpoint": "/elsewhere/weights_epoch_9.pt"}))
    ev_fails(*new, match="checkpoint: /elsewhere")
    (pdir / "metrics.json").write_text(saved)
    (pdir / "planning_episodes.csv").write_text("row,episode\n1,0\n2,0\n")
    ev_fails(*new, match="not the same starts", plans=True)
    assert not gone.exists()
    ev_run(*new)  # without planning there is nothing to mismatch
    assert gone.exists()


def test_start_rows_is_lewms_sampling():
    """cube_planning.start_rows = the loop it replaced in run_planning (LeWM eval.py's sampling)."""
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
    # extra starts (--plan-extra): the first ones unchanged, the rest drawn as run_planning did before
    pool = np.setdiff1d(valid[: len(valid) - 1], want)
    more = np.sort(np.random.default_rng([42, 1]).choice(pool, size=20, replace=False))
    np.testing.assert_array_equal(start_rows(rows_ep, step, 30, 42, 25, extra=20), np.concatenate([want, more]))


def test_dev_metrics_score_only_the_extra_starts():
    n = 10
    res = {"position": np.arange(n), "success": np.array([True] * 6 + [False] * 3 + [True]), "seconds": 1.0,
           "move_cm": np.full(n, 10.0), "goal_yaw_change_deg": np.zeros(n)}
    dev = sb.dev_metrics(res, 6)
    assert dev["plan/dev/all/success"] == pytest.approx(0.25) and dev["plan/dev/all/n"] == 4
    assert all(k.startswith("plan/dev/") for k in dev)
    assert sb.dev_metrics(res, 10) == {}  # no --plan-extra: no dev split


def test_snap_verdict_is_the_drift_rule():
    src = {"plan/all/success": 0.8, "pdrift/k10/pos_self_cm/model": 2.4, "drift/k10/model": 0.30,
           "pdrift/k10/pos_cm/model": 2.5}
    better = {"plan/all/success": 0.85, "pdrift/k10/pos_self_cm/model": 1.5, "drift/k10/model": 0.25,
              "pdrift/k10/pos_cm/model": 2.3}
    v = sb.snap_verdict(src, better)
    assert v["verdict"] == "ok by the drift rule: drift not worse, planning up"
    assert v["pos_self_cm_k10"] == pytest.approx(-0.9) and v["plan_all"] == pytest.approx(0.05)
    assert sb.snap_verdict(src, {**better, "drift/k10/model": 0.31})["verdict"].startswith("not a win")
    assert sb.snap_verdict(src, {**better, "plan/all/success": 0.7})["verdict"].endswith("no planning gain")
    # a 600-start pass: the verdict reads the first 200 (reported), not the mean that includes the dev split
    f = "plan/first200/all/success"
    both = sb.snap_verdict({**src, f: 0.80}, {**better, f: 0.78})
    assert both["plan_all"] == pytest.approx(-0.02) and both["verdict"].endswith("no planning gain")
    # settings other than the defaults need a dev-split score before planning gets a verdict
    default = {"kind": "knn", "alpha": 0.3, "k": 8, "metric": "l2", "every": 1, "fit_sha256": "x"}
    assert sb.tuned(default) == [] and sb.tuned({**default, "alpha": 0.2, "every": 2}) == ["alpha 0.2", "every 2"]
    assert sb.snap_verdict(src, better, default)["verdict"].endswith("planning up")
    k1 = {**default, "k": 1}
    assert sb.snap_verdict(src, better, k1)["verdict"].startswith("no planning verdict: drift not worse, but k 1 is not")
    assert sb.snap_verdict(src, {**better, "plan/dev/all/success": 0.8}, k1)["verdict"].endswith("planning up")
    assert sb.snap_verdict(src, {**better, "drift/k10/model": 0.31}, k1)["verdict"].startswith("not a win")
    from eval_summary import snap_line

    line = snap_line({"metrics": src}, {"metrics": better, "snapback": {"settings": k1}})
    assert "no planning verdict" in line
    assert "cannot be checked" in sb.snap_verdict({"plan/all/success": 0.8}, better)["verdict"]
