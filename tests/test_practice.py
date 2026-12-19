"""I23 practice mode of jepa_research.sleep: the predictor retrained on its own executed plans."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research import reality_fitness as rf
from jepa_research.evaluation import load_model
from jepa_research.practice import Practice, held_out, read_record
from jepa_research.precision import PLANNER_CONTEXT, PLANNER_WINDOW, file_sha256, planner_dream, planner_rollout
from jepa_research.proposal import encoder_fingerprint
from jepa_research.sleep import SleepTrainer, dream, sleep_config
from jepa_research.train import Trainer

H, K = 3, 2  # history_size; blocks per plan (the real planner's is 5)


@pytest.fixture
def source(smoke_cfg, fake, tmp_path):
    """A finished tiny run whose predictor does react to actions (LeWM's action gates start at zero)."""
    tr = Trainer(smoke_cfg("trainer.max_steps=3", "aux_loss=idm", "model.predictor.dropout=0.1"), data=fake(), run_dir=tmp_path / "src")
    tr.fit()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in tr.model.predictor.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    torch.save(tr.model.state_dict(), tmp_path / "src" / "checkpoints" / "weights_epoch_1.pt")
    return tmp_path / "src"


def weights(run):
    return sorted((run / "checkpoints").glob("weights_epoch_*.pt"))[-1]


def make_record(path, run, n=40, seed=0, first_episode=0, meta=(), **arrays):
    """n plans, two per episode, as the recorder would save them for the model of `run`."""
    model, g = load_model(weights(run))[0].eval(), np.random.default_rng(seed)
    z0 = g.normal(size=(n, 192)).astype("f4")
    act = g.normal(size=(n, K, 10)).astype("f4")
    with torch.no_grad():
        zhat = planner_dream(model, torch.from_numpy(z0)[:, None], model.action_encoder(torch.from_numpy(act)),
                             PLANNER_CONTEXT, K, PLANNER_WINDOW).numpy()
    z = z0[:, None] + g.normal(size=zhat.shape).astype("f4").cumsum(1)
    a = {"env": np.arange(n) // 2 % 4, "plan": np.arange(n) % 2, "episode": first_episode + np.arange(n) // 2,
         "z0": z0, "z": z, "zhat": zhat, "zg": z0, "actions": act, "success_step": np.full(n, -1),
         "label_cube_pos": np.full((n, K + 1, 3), np.nan), **arrays}
    m = {"format": 2, "encoder_fingerprint": encoder_fingerprint(model, 56).tolist(), "img_size": 56,
         "checkpoint_identity": {"sha256": file_sha256(weights(run))}, **dict(meta)}
    rf.save_record(path, {k: v for k, v in a.items() if v is not None}, {k: v for k, v in m.items() if v is not None})
    return path


def trainer(source, fake, run_dir, records=(), *ov, cls=SleepTrainer, mode="practice", clips=None):
    ov = [f"sleep.k={K}", f"sleep.mode={mode}", *ov]
    if records:
        ov.append(f"sleep.practice.records=[{','.join(map(str, records))}]")
    cfg = sleep_config(source, ov)
    return cls(cfg, data=fake(t=H + K, batch_size=clips or 4), run_dir=run_dir)


def episodes(tr):
    return list(OmegaConf.load(tr.run_dir / "config.yaml").sleep.practice.episodes)


def same(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_practice_rollout_is_the_recorded_dream_and_carries_gradients(source, fake, tmp_path):
    r = make_record(tmp_path / "r.npz", source)
    tr = trainer(source, fake, tmp_path / "p", [r])
    p = tr.practice
    tr.model.eval()
    every = np.arange(40)
    got = p.imagine(tr.model, every)
    np.testing.assert_allclose(got.detach().numpy(), rf.load_record(r)[0]["zhat"], atol=1e-5)
    (got - p.z).pow(2).mean().backward()
    for part in ("predictor", "pred_proj", "action_encoder"):
        assert sum(q.grad.abs().sum() for q in getattr(tr.model, part).parameters() if q.grad is not None) > 0, part
    assert p.check_reproduces(tr.model, file_sha256(weights(source))) == 40
    p.actions = p.actions.flip(0)  # the wrong actions are noticed
    with pytest.raises(RuntimeError, match="does not give the recorded dreams"):
        p.check_reproduces(tr.model, file_sha256(weights(source)))
    assert p.check_reproduces(tr.model, "another checkpoint") == 0


def test_loss_is_the_share_weighted_mix(source, fake, tmp_path):
    tr = trainer(source, fake, tmp_path / "p", [make_record(tmp_path / "r.npz", source)], "sleep.practice.share=0.25")
    assert tr.n_practice == 2 and tr.cfg.loader.batch_size == 8
    tr.model.eval()
    batch = tr.to_device(next(iter(tr.data.train)))
    loss, logs = tr.losses(batch)
    i = tr.practice.draw(2, 0, tr.cfg.seed)
    own = (tr.practice.imagine(tr.model, i) - tr.practice.z[i]).pow(2).mean()
    torch.testing.assert_close(logs["practice_loss"], own.detach())
    torch.testing.assert_close(loss, (4 * logs["expert_loss"] + 2 * own) / 6)  # 4 clips here, 2 plans
    tr.n_practice = 0
    torch.testing.assert_close(tr.losses(batch)[0].detach(), logs["expert_loss"], rtol=0, atol=0)


def test_the_batch_is_split_between_clips_and_plans(source, tmp_path, monkeypatch):
    from jepa_research import sleep

    seen = {}
    monkeypatch.setattr(sleep, "load_dataset", lambda c: None)
    monkeypatch.setattr(sleep, "val_episodes", lambda d, c: np.array([7]))
    monkeypatch.setattr(sleep, "build_data", lambda c, d, val_episodes: seen.update(c=c, held=val_episodes))
    cfg = sleep_config(source, ["sleep.mode=practice", "sleep.practice.records=[r.npz]", "loader.batch_size=64"])
    sleep.build_sleep_data(cfg)
    assert seen["c"].loader.batch_size == 32 and cfg.loader.batch_size == 64 and seen["held"].tolist() == [7]
    cfg.sleep.practice.share = 0
    sleep.build_sleep_data(cfg)
    assert seen["c"].loader.batch_size == 64


def test_run_keeps_the_best_held_out_step_and_the_notes(source, fake, tmp_path, monkeypatch):
    r = make_record(tmp_path / "r.npz", source)
    ov = ("sleep.practice.steps=8", "sleep.practice.check_every=3", "optimizer.lr=1e-2")
    tr = trainer(source, fake, tmp_path / "p", [r], *ov)
    frozen = {k: v.clone() for k, v in tr.model.state_dict().items() if k.startswith(("encoder.", "projector."))}
    real = Practice.error
    fake_err = {3: 2.0, 6: 1.0, 8: 3.0}  # step 6 must win
    monkeypatch.setattr(Practice, "error", lambda self, m, i: fake_err.get(tr.step, real(self, m, i)))
    tr.fit()
    assert tr.step == 8  # 6 clip batches per pass: two passes
    info = json.loads((tmp_path / "p" / "practice.json").read_text())
    assert info["chosen_step"] == 6 and info["held_out_practice_error"] == {"3": 2.0, "6": 1.0, "8": 3.0}
    model, _ = load_model(weights(tmp_path / "p"))  # what the eval loads
    kept = torch.load(tmp_path / "p" / "checkpoints" / "practice_step_6.pt")
    last = torch.load(tmp_path / "p" / "checkpoints" / "practice_step_8.pt")
    state = model.state_dict()
    assert all(torch.equal(state[k], v) for k, v in kept.items())
    assert any(not torch.equal(state[k], v) for k, v in last.items())
    assert all(torch.equal(state[k], v) for k, v in frozen.items())
    ev = pd.read_csv(tmp_path / "p" / "practice_events.csv")
    assert ev["step"].tolist() == [3, 6, 8]
    assert {"dream_k1", "dream_mean", "practice_val_error", "practice_skill_val_k2"} <= set(ev.columns)
    val = pd.read_csv(tmp_path / "p" / "val.csv").iloc[-1]  # the kept step's scores, not the last step's
    assert val["dream_k2"] == pytest.approx(ev["dream_k2"][1]) and val["dream_k2"] != pytest.approx(ev["dream_k2"][2])
    assert np.isfinite(val["before/practice_skill_val_k1"])


def test_practice_learns_the_plans(source, fake, tmp_path):
    """Real notes = what a changed model would imagine: learnable, so the training plans' error must fall."""
    r = make_record(tmp_path / "r.npz", source)
    rec, meta = rf.load_record(r)
    rf.save_record(r, {**rec, "z": rec["zhat"] + 1.0}, meta)
    tr = trainer(source, fake, tmp_path / "p", [r], "sleep.practice.steps=40", "optimizer.lr=1e-2")
    before = tr.practice.error(tr.model.eval(), tr.practice.val)
    tr.fit()
    assert tr.practice.error(tr.model.eval(), tr.practice.val) < 0.7 * before


def test_held_out_episodes_never_train_and_stay_held_out(source, fake, tmp_path):
    a = make_record(tmp_path / "a.npz", source, n=200)
    b = make_record(tmp_path / "b.npz", source, n=200, seed=1, first_episode=50)  # overlaps a's episodes 50..99
    tr = trainer(source, fake, tmp_path / "p", [a, b])
    p = tr.practice
    ids = np.concatenate([rf.load_record(f)[0]["episode"] for f in (a, b)])
    np.testing.assert_array_equal(p.episode, ids)  # the recording's episode, not `env` (the place in a batch)
    used = np.concatenate([p.draw(16, s, 0) for s in range(300)])
    val = set(p.episode[p.val].tolist())
    assert val and not val & set(p.episode[used].tolist())
    assert set(used.tolist()) == set(p.train.tolist()) and len(p.train) + len(p.val) == 400
    alone = Practice([a], tr.model, K, 0.2, tr.cfg.data_seed)
    assert set(alone.episode[alone.val].tolist()) == {e for e in val if e < 100}  # the same split in every round
    assert 0.17 < held_out(np.arange(5000), 0.2, 0).mean() < 0.23
    assert not np.array_equal(held_out(np.arange(50), 0.5, 0), held_out(np.arange(50), 0.5, 1))


def test_refused_records(source, fake, smoke_cfg, tmp_path):
    def refuse(match, **kw):
        path = make_record(tmp_path / "bad.npz", source, **kw)
        with pytest.raises(ValueError, match=match):
            trainer(source, fake, tmp_path / "x", [path])

    refuse("format 1", meta={"format": None})
    refuse("no encoder fingerprint", meta={"encoder_fingerprint": None})
    refuse("lacks actions", actions=None)
    refuse("NaN", actions=np.full((40, K, 10), np.nan, "f4"))
    refuse("sleep.k", z=np.zeros((40, 5, 192), "f4"))
    other = Trainer(smoke_cfg("seed=5", "trainer.max_steps=3"), data=fake(), run_dir=tmp_path / "other")
    other.fit()
    with pytest.raises(ValueError, match="another encoder"):
        trainer(source, fake, tmp_path / "x", [make_record(tmp_path / "o.npz", tmp_path / "other")])
    good = make_record(tmp_path / "g.npz", source)
    with pytest.raises(ValueError, match="listed twice"):
        trainer(source, fake, tmp_path / "x", [good, good])


def test_a_record_needs_no_batch_bookkeeping(source, tmp_path):
    """The record command writes `position`, not `env`."""
    assert len(read_record(make_record(tmp_path / "r.npz", source, env=None, plan=None))[0]["z0"]) == 40


def test_labels_are_never_read(source, fake, tmp_path, monkeypatch):
    r, read = make_record(tmp_path / "r.npz", source), []
    get = np.lib.npyio.NpzFile.__getitem__
    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", lambda self, k: (read.append(k), get(self, k))[1])
    trainer(source, fake, tmp_path / "p", [r], "sleep.practice.steps=2").fit()
    assert "z0" in read and not [k for k in read if k.startswith("label_")]
    assert not [k for k in read_record(r)[0] if k.startswith("label_")]


@pytest.mark.parametrize("with_records", [False, True])
def test_share_0_trains_exactly_as_sleep(with_records, source, fake, tmp_path):
    """Also with records given (scored, never trained on) and with checks in between."""
    recs = [make_record(tmp_path / "r.npz", source)] if with_records else []
    a = trainer(source, fake, tmp_path / "s", (), "sleep.epochs=2", "sleep.max_steps=9", mode="sleep")
    assert any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in a.model.predictor.modules())  # else checks could hide
    a.fit()  # before b is built: building a run seeds the global generators
    b = trainer(source, fake, tmp_path / "c", recs, "sleep.practice.share=0", "sleep.practice.steps=9",
                "sleep.practice.check_every=2")
    b.fit()
    assert a.step == b.step == 9 and same(a.model, b.model)
    la, lb = (pd.read_csv(t.run_dir / "train.csv")["loss"] for t in (a, b))
    pd.testing.assert_series_equal(la, lb, rtol=0, atol=0)
    if with_records:
        assert "practice_val_error" in pd.read_csv(tmp_path / "c" / "practice_events.csv")
        info = json.loads((tmp_path / "c" / "practice.json").read_text())
        assert info["trained_on_them"] is False and "chosen_step" not in info
    assert episodes(b) == []


def test_stop_at_follows_the_full_curve(source, fake, tmp_path):
    full = trainer(source, fake, tmp_path / "f", (), "sleep.practice.share=0", "sleep.practice.steps=9")
    cut = trainer(source, fake, tmp_path / "c", (), "sleep.practice.share=0", "sleep.practice.steps=9", "sleep.practice.stop_at=4")
    full.fit(), cut.fit()
    lr = [pd.read_csv(t.run_dir / "train.csv")["lr"].tolist() for t in (full, cut)]
    assert cut.step == 4 and lr[1] == lr[0][:4] and weights(tmp_path / "c").exists()


def test_resume_matches_uninterrupted(source, fake, tmp_path):
    r = make_record(tmp_path / "r.npz", source)
    ov = ("sleep.practice.steps=14", "sleep.practice.check_every=4", "checkpoint.every_steps=2", "checkpoint.every_minutes=null")
    full = trainer(source, fake, tmp_path / "full", [r], *ov)
    full.fit()

    class Crash(SleepTrainer):
        def train_step(self, batch):
            if self.step == 9:
                raise KeyboardInterrupt
            return super().train_step(batch)

    with pytest.raises(KeyboardInterrupt):
        trainer(source, fake, tmp_path / "res", [r], *ov, cls=Crash).fit()
    resumed = trainer(source, fake, tmp_path / "res", [r], *ov)
    resumed.fit()
    assert same(full.model, resumed.model)
    a, b = (json.loads((tmp_path / d / "practice.json").read_text()) for d in ("full", "res"))
    assert a == b
    with pytest.raises(ValueError, match="the records differ"):
        trainer(source, fake, tmp_path / "res", [make_record(tmp_path / "r2.npz", source, seed=3)], *ov).fit()


def test_stopped_right_after_the_last_step_still_keeps_the_best(source, fake, tmp_path):
    r = make_record(tmp_path / "r.npz", source)
    ov = ("sleep.practice.steps=4", "sleep.practice.check_every=2")

    class Crash(SleepTrainer):
        def validate(self):  # what a spot reclaim at the last step leaves behind
            self.save(mid_epoch=True)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        trainer(source, fake, tmp_path / "p", [r], *ov, cls=Crash).fit()
    trainer(source, fake, tmp_path / "p", [r], *ov).fit()
    best = json.loads((tmp_path / "p" / "practice.json").read_text())["chosen_step"]
    state = load_model(weights(tmp_path / "p"))[0].state_dict()
    assert all(torch.equal(state[k], v) for k, v in
               torch.load(tmp_path / "p" / "checkpoints" / f"practice_step_{best}.pt").items())


def test_a_folder_holding_another_run_is_refused(source, fake, tmp_path):
    r1, r2 = make_record(tmp_path / "r1.npz", source), make_record(tmp_path / "r2.npz", source, seed=1)
    steps = ("sleep.practice.steps=2", "sleep.practice.round=1")
    trainer(source, fake, None, [r1], *steps).fit()
    run = tmp_path / (OmegaConf.load(source / "config.yaml").run_name + "-practice1")
    files = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}

    def refuse(match, src=source, records=(r1,), *ov):
        tr = trainer(src, fake, run, records, *steps, *ov)
        tr.train_step = tr.try_resume = None  # neither may be reached
        with pytest.raises(ValueError, match=match):
            tr.fit()
        assert files == {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}

    # the control given the practice run's round number: it would have returned the practice model
    refuse("holds a different run.*share was 0.5, now 0", source, (), "sleep.practice.share=0")
    refuse("share was 0.5, now 0", source, (r1,), "sleep.practice.share=0")
    refuse("the records differ", source, (r2,))
    refuse("the records differ", source, (r1, r2))
    refuse("stop_at was None, now 1", source, (r1,), "sleep.practice.stop_at=1")
    cfg = OmegaConf.load(run / "config.yaml")  # a run started before source_sha256 was recorded still resumes
    assert cfg.sleep.pop("source_sha256") == file_sha256(weights(source))
    OmegaConf.save(cfg, run / "config.yaml")
    trainer(source, fake, run, [r1], *steps).fit()
    copy = tmp_path / "moved" / "src"  # the same source in another place is the same run; other weights are not
    shutil.copytree(source, copy)
    trainer(copy, fake, run, [r1], *steps).fit()
    files = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    state = torch.load(weights(copy))
    state["pred_proj.net.0.weight" if "pred_proj.net.0.weight" in state else next(k for k in state if k.startswith("pred_proj"))] += 1
    torch.save(state, weights(copy))
    refuse("source_sha256", copy)
    (run / "config.yaml").unlink()
    files.pop(run / "config.yaml")
    refuse("no config.yaml")


def test_rounds_chain(source, fake, tmp_path):
    """Round 2 starts from round 1's output and uses both records; only its own weights' record is replayed."""
    one = trainer(source, fake, None, [make_record(tmp_path / "r1.npz", source)], "sleep.practice.steps=2")
    one.fit()
    base = OmegaConf.load(source / "config.yaml").run_name
    assert one.run_dir == tmp_path / f"{base}-practice1"
    r2 = make_record(tmp_path / "r2.npz", one.run_dir, seed=1, first_episode=500)
    two = trainer(one.run_dir, fake, None, [tmp_path / "r1.npz", r2], "sleep.practice.steps=2")
    assert two.run_dir == tmp_path / f"{base}-practice2"
    assert two.practice.check_reproduces(two.model.eval(), file_sha256(weights(one.run_dir))) == 40
    two.fit()
    info = json.loads((two.run_dir / "practice.json").read_text())
    assert [f["plans"] for f in info["records"]] == [40, 40]
    # config.yaml lists every episode given, held-out ones too: the eval refuses to score on them
    assert episodes(one) == [*range(20)] and episodes(two) == [*range(20), *range(500, 520)]
    r3 = make_record(tmp_path / "r3.npz", two.run_dir, seed=2, first_episode=900, meta={"train_episodes": [900, 999]})
    three = trainer(two.run_dir, fake, None, [r3], "sleep.practice.steps=2", "sleep.practice.round=3")
    assert three.cfg.sleep.practice.episodes == [*range(20), *range(500, 520), *range(900, 920), 999]
    # kept by whatever is trained from it, with other records, none at all, or in another mode
    control = sleep_config(two.run_dir, ["sleep.mode=practice", "sleep.practice.share=0"])
    for cfg in (control, sleep_config(two.run_dir, [])):
        assert cfg.sleep.practice.episodes == episodes(two)


def test_config(source, tmp_path):
    P = ["sleep.mode=practice"]
    cfg = sleep_config(source, [*P, "sleep.practice.records=[a.npz,b.npz]"])
    assert cfg.run_name.endswith("-practice2") and cfg.sleep.practice.steps == 4000 and cfg.sleep.practice.share == 0.5
    assert sleep_config(source, [*P, "sleep.practice.share=0"]).run_name.endswith("-practice0")
    assert "practice" not in sleep_config(source, []).sleep
    for ov, match in ((P, "needs sleep.practice.records"), (["sleep.practice.share=0"], "needs sleep.mode=practice"),
                      ([*P, "sleep.practice.share=1"], "share"), ([*P, "sleep.practice.share=0", "sleep.max_steps=5"], "practice.steps"),
                      ([*P, "sleep.practice.share=0", "sleep.practice.stop_at=5000"], "stop_at"),
                      ([*P, "sleep.practice.share=0", "sleep.practice.stpes=5"], "unknown"),
                      (["sleep.practice.expert_planner_share=0.5"], "needs sleep.mode=practice"),
                      (["sleep.mode=nap", "sleep.practice.expert_planner_share=0.5"], "needs sleep.mode=practice"),
                      ([*P, "sleep.practice.share=0", "sleep.practice.expert_planner_share=1.1"], "expert_planner_share must be"),
                      ([*P, "sleep.practice.share=0", "sleep.practice.expert_planner_share=-0.1"], "expert_planner_share must be"),
                      ([*P, "sleep.practice.share=0", "sleep.practice.expert_planner_share=0.01"], "rounds to no clip")):
        with pytest.raises(ValueError, match=match):
            sleep_config(source, ov)
    done = tmp_path / (OmegaConf.load(source / "config.yaml").run_name + "-practice1")
    (done / "checkpoints").mkdir(parents=True)
    c = OmegaConf.load(source / "config.yaml")
    c.run_name = done.name
    OmegaConf.save(c, done / "config.yaml")
    (done / "checkpoints" / "weights_epoch_1.pt").touch()
    with pytest.raises(ValueError, match="overwrite its own source"):
        sleep_config(done, [*P, "sleep.practice.records=[a.npz]"])


def by_hand(tr, batch, n_one):
    """Squared error of each expert clip: the first n_one dreamed from one real note, the rest from three."""
    z, a = tr.notes(batch)
    one = planner_rollout(tr.model, z[:, H - 1:], a[:, H - 1:], context=PLANNER_CONTEXT, k=K, window=PLANNER_WINDOW)
    pred = torch.cat([one[:n_one], dream(tr.model, z, a, H, K)[n_one:]])
    return (pred - z[:, H:H + K]).pow(2)


@pytest.mark.parametrize("share", [0, 0.5])
@pytest.mark.parametrize("s,n_one", [(0.0, 0), (0.25, 1), (0.5, 2), (1.0, 4)])
def test_expert_clips_in_the_planners_form(share, s, n_one, source, fake, tmp_path):
    recs = [make_record(tmp_path / "r.npz", source)] if share else []
    tr = trainer(source, fake, tmp_path / "p", recs, f"sleep.practice.share={share}", f"sleep.practice.expert_planner_share={s}")
    tr.model.eval()
    batch = tr.to_device(next(iter(tr.data.train)))
    loss, logs = tr.losses(batch)
    per = by_hand(tr, batch, n_one)
    assert len(per) == 4
    if share:  # 4 clips, 4 plans: every example counts the same
        i = tr.practice.draw(4, 0, tr.cfg.seed)
        own = (tr.practice.imagine(tr.model, i) - tr.practice.z[i]).pow(2)
        torch.testing.assert_close(loss, torch.cat([per, own]).mean())
        torch.testing.assert_close(logs["expert_loss"], per.mean().detach())
    else:
        torch.testing.assert_close(loss, per.mean())
    one, three = ([k for k in logs if k.startswith(f"{name}_mse_k")] for name in ("expert_planner", "dream"))
    assert len(one) == K * (n_one > 0) and len(three) == K * (n_one < 4)
    if n_one:
        torch.testing.assert_close(torch.stack([logs[k] for k in one]), per[:n_one].mean((0, 2)).detach())
        assert not torch.allclose(per[:n_one], by_hand(tr, batch, 0)[:n_one])  # the two forms do differ
    if s == 0:  # bit for bit what it was before the key existed
        z, a = tr.notes(batch)
        old = (dream(tr.model, z, a, H, K) - z[:, H:H + K]).pow(2).mean(dim=(0, 2))
        if share:
            own = own.mean(dim=(0, 2))
            assert torch.equal(loss, (4 * old.mean() + 4 * own.mean()) / 8)
        else:
            assert torch.equal(loss, old.mean())
    loss.backward()
    assert all(q.grad is None for m in tr.frozen() for q in m.parameters())
    assert sum(q.grad.abs().sum() for q in tr.model.predictor.parameters() if q.grad is not None) > 0


@pytest.mark.parametrize("s", [0.0, 0.5])
def test_the_control_trains_and_logs_the_one_note_error(s, source, fake, tmp_path):
    tr = trainer(source, fake, tmp_path / "c", (), "sleep.practice.share=0", f"sleep.practice.expert_planner_share={s}",
                 "sleep.practice.steps=4", "sleep.practice.check_every=2")
    before = {k: v.clone() for k, v in tr.model.state_dict().items()}
    tr.fit()
    after = tr.model.state_dict()
    assert all(torch.equal(after[k], v) for k, v in before.items() if k.startswith(("encoder.", "projector.")))
    assert any(not torch.equal(after[k], v) for k, v in before.items() if k.startswith("predictor."))
    assert ("expert_planner_mse_k1" in pd.read_csv(tr.run_dir / "train.csv")) == (s > 0)
    ev = pd.read_csv(tr.run_dir / "practice_events.csv")
    assert ev["step"].tolist() == [2, 4]
    err = real = 0  # the last check, by hand on the held-out clips
    tr.model.eval()
    notes = []
    with torch.no_grad():
        for batch in tr.data.val:
            batch = tr.to_device(batch)
            err, real = err + by_hand(tr, batch, len(batch["action"])).sum((0, 2)), real + len(batch["action"])
            notes.append(tr.notes(batch)[0][:, H:H + K].reshape(-1, 192))
    z = torch.cat(notes).double()
    want = err.double() / real / (z - z.mean(0)).pow(2).sum(1).mean()
    got = ev[[f"dream_one_note_k{j + 1}" for j in range(K)]].iloc[-1].to_numpy()
    np.testing.assert_allclose(got, want.numpy(), rtol=1e-4)
    assert ev["dream_one_note_mean"].iloc[-1] == pytest.approx(got.mean())
    assert not np.allclose(got, ev[[f"dream_k{j + 1}" for j in range(K)]].iloc[-1])
    for f in ("val.csv", "dream_before.json"):  # nowhere else
        assert "one_note" not in (tr.run_dir / f).read_text()


def test_expert_planner_share_is_part_of_the_run(source, fake, tmp_path):
    ov = ("sleep.practice.share=0", "sleep.practice.steps=2")
    run = tmp_path / "c"
    trainer(source, fake, run, (), *ov).fit()
    cfg = OmegaConf.load(run / "config.yaml")
    assert cfg.sleep.practice.pop("expert_planner_share") == 0.0  # as a folder written before the key existed
    for old in (False, True):
        if old:
            OmegaConf.save(cfg, run / "config.yaml")
        with pytest.raises(ValueError, match="expert_planner_share was 0.0, now 0.5"):
            trainer(source, fake, run, (), *ov, "sleep.practice.expert_planner_share=0.5").fit()
    trainer(source, fake, run, (), *ov).fit()


def test_planner_dream_is_the_rollout_without_gradients():
    assert planner_dream.__wrapped__ is planner_rollout
