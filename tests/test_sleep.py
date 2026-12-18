"""S5 sleep phase: predictor-only retraining of a finished run (jepa_research.sleep)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from conftest import T, tworoom_available
from jepa_research.evaluation import load_model
from jepa_research.evaluation import open_loop
from jepa_research.sleep import SleepTrainer, dream, sleep_config
from jepa_research.train import Trainer, jepa_forward

H = 3  # history_size


@pytest.fixture
def source(smoke_cfg, fake, tmp_path):
    """A finished (tiny) training run: config.yaml + checkpoints/weights_epoch_1.pt."""
    cfg = smoke_cfg("trainer.max_steps=3", "aux_loss=idm")
    run = tmp_path / "src"
    Trainer(cfg, data=fake(), run_dir=run).fit()
    return run


def sleeper(source, fake, run_dir, *overrides, k=2, **data_kw):
    cfg = sleep_config(source, [f"sleep.k={k}", *overrides])
    return SleepTrainer(cfg, data=fake(t=H + k, **data_kw), run_dir=run_dir)


def frozen_state(model):
    return {f"{n}.{k}": v.clone() for n in ("encoder", "projector")
            for k, v in getattr(model, n).state_dict().items()}


def test_names_and_config(source):
    cfg = sleep_config(source, [])
    assert cfg.run_name.endswith("-idm-s0-sleep") and cfg.sleep.k == 5 and cfg.sleep.mode == "sleep"
    assert sleep_config(source, ["sleep.mode=nap"]).run_name.endswith("-s0-nap")
    assert sleep_config(source, ["sleep.k=10"]).run_name.endswith("-s0-sleep10")
    assert cfg.sleep.source_weights == "weights_epoch_1.pt"
    src = OmegaConf.load(source / "config.yaml")
    assert "sleep" not in src  # a training run's config has no sleep section
    for key in ("history_size", "num_preds", "img_size", "data", "streams"):  # the eval reads these unchanged
        assert cfg[key] == src[key]
    with pytest.raises(ValueError, match="sleep or nap"):
        sleep_config(source, ["sleep.mode=dream"])


@pytest.mark.parametrize("mode", ["sleep", "nap"])
def test_notes_bit_identical_and_eval_loads_it(mode, source, fake, tmp_path):
    tr = sleeper(source, fake, tmp_path / mode, f"sleep.mode={mode}", "sleep.max_steps=3")
    before = frozen_state(tr.model)
    head = {k: v.clone() for k, v in tr.model.state_dict().items() if k.startswith("pred_proj") and "running" in k}
    pred = [p.detach().clone() for p in tr.model.predictor.parameters()]
    tr.fit()
    for k, v in frozen_state(tr.model).items():  # weights AND BatchNorm buffers
        assert torch.equal(v, before[k]), k
    for k, v in head.items():  # pred_proj BatchNorm on the planner's running statistics
        assert torch.equal(tr.model.state_dict()[k], v), k
    assert any(not torch.equal(p, q) for p, q in zip(tr.model.predictor.parameters(), pred))

    run = tmp_path / mode
    model, info = load_model(run / "checkpoints" / "weights_epoch_1.pt")  # the eval's loader
    assert info["epoch"] == 1
    for k, v in frozen_state(model).items():
        assert torch.equal(v, before[k]), k
    cfg = OmegaConf.load(run / "config.yaml")
    assert cfg.sleep.mode == mode and cfg.sleep.source == str(source.resolve())
    before_err = json.loads((run / "dream_before.json").read_text())
    val = pd.read_csv(run / "val.csv")
    assert {"dream_k1", "dream_k2", "before/dream_k1", "before/dream_k2"} <= set(val.columns)
    assert val["before/dream_k2"].iloc[-1] == pytest.approx(before_err["dream_k2"])


def test_check_frozen_catches_a_changed_note(source, fake, tmp_path):
    tr = sleeper(source, fake, tmp_path / "s", "sleep.max_steps=1")
    tr.check_frozen()
    with torch.no_grad():
        next(tr.model.projector.parameters()).add_(1e-3)
    with pytest.raises(RuntimeError, match="no longer the source"):
        tr.check_frozen()


def test_nap_k1_is_the_training_loss(source, fake, tmp_path):
    tr = sleeper(source, fake, tmp_path / "n", "sleep.mode=nap", k=1)
    batch = tr.to_device(next(iter(tr.data.train)))
    assert batch["pixels"].size(1) == T
    tr.set_modes()
    nap, _ = tr.losses(batch)
    _, pred_loss = jepa_forward(tr.model, batch, tr.cfg)  # same modes: frozen encoder, BatchNorm eval
    torch.testing.assert_close(nap, pred_loss, rtol=0, atol=0)


def test_sleep_feeds_back_its_own_guesses(source, fake, tmp_path):
    """Step 2 of the dream starts from the step-1 GUESS, and its gradient reaches step 1."""
    tr = sleeper(source, fake, tmp_path / "s", k=2)
    batch = tr.to_device(next(iter(tr.data.train)))
    tr.set_modes()
    loss, logs = tr.losses(batch)
    z, a = tr.notes(batch)
    g1 = tr.model.predict(z[:, :H], a[:, :H])[:, -1:]
    fed = torch.cat([z[:, 1:H], g1], 1)
    g2 = tr.model.predict(fed, a[:, 1:H + 1])[:, -1]
    torch.testing.assert_close(logs["dream_mse_k2"], (g2 - z[:, H + 1]).pow(2).mean().detach())
    torch.testing.assert_close(loss, ((g1[:, 0] - z[:, H]).pow(2).mean() + (g2 - z[:, H + 1]).pow(2).mean()) / 2)
    tr.model.eval()
    torch.testing.assert_close(dream(tr.model, z, a, H, 2), open_loop(tr.model, z, a, H, 2), rtol=0, atol=0)
    tr.set_modes()
    teacher = tr.model.predict(z[:, 1:H + 1], a[:, 1:H + 1])[:, -1]  # fed the real note instead
    assert not torch.allclose(teacher, g2)
    # the step-2 error pushes on the step-1 guess (backprop through the fed-back note)
    g1r = g1.detach().requires_grad_(True)
    e2 = (tr.model.predict(torch.cat([z[:, 1:H], g1r], 1), a[:, 1:H + 1])[:, -1] - z[:, H + 1]).pow(2).mean()
    (gg,) = torch.autograd.grad(e2, g1r)
    assert gg.abs().sum() > 0


def test_resume_matches_uninterrupted(source, fake, tmp_path):
    ov = ("sleep.epochs=2", "checkpoint.every_steps=2", "checkpoint.every_minutes=null")
    full = sleeper(source, fake, tmp_path / "full", *ov)
    full.fit()

    class Crash(SleepTrainer):
        def train_step(self, batch):
            if self.step == 9:  # 6 steps/epoch: mid epoch 2, last save after step 8
                raise KeyboardInterrupt
            return super().train_step(batch)

    cfg = sleep_config(source, ["sleep.k=2", *ov])
    with pytest.raises(KeyboardInterrupt):
        Crash(cfg, data=fake(t=H + 2), run_dir=tmp_path / "res").fit()
    resumed = sleeper(source, fake, tmp_path / "res", *ov)
    resumed.fit()
    assert full.step == resumed.step == 12
    for p, q in zip(full.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    a, b = (pd.read_csv(t.run_dir / "train.csv").drop_duplicates("step", keep="last").set_index("step")["loss"]
            for t in (full, resumed))
    pd.testing.assert_series_equal(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not tworoom_available(), reason="needs ~/.stable-wm/tworoom.h5")
def test_held_out_episodes_are_the_source_runs(smoke_cfg):
    from jepa_research.data import load_dataset
    from jepa_research.evaluation import val_episodes
    from jepa_research.sleep import build_sleep_data

    cfg = smoke_cfg()
    cfg.sleep = {"k": 5}
    held = val_episodes(load_dataset(cfg), cfg)  # what training and the eval hold out
    data = build_sleep_data(cfg)
    for loader, inside in ((data.train, False), (data.val, True)):
        ds = loader.dataset
        eps = np.asarray(ds.dataset.clip_indices)[ds.indices, 0]
        assert np.isin(eps, held).all() if inside else not np.isin(eps, held).any()
    assert next(iter(data.val))["pixels"].size(1) == H + 5
