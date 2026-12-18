"""Resuming mid-epoch (spot interruption) must equal never stopping.

Fake data: 24 train clips, batch 4 = 6 steps/epoch; 2 epochs = 12 steps."""
import os
import signal

import pandas as pd
import pytest
import torch

from jepa_research.data import EpochSampler
from jepa_research.train import Trainer

ARMS = {
    "sigreg": [],
    "sigreg+idm": ["aux_loss=idm"],
    "sigreg+idmshuf": ["aux_loss=idm", "idm.shuffle_actions=true"],
    "sigreg+bc": ["aux_loss=bc"],
    "sigreg+idm+slow": ["aux_loss=idm", "streams.slow.enabled=true"],
    # the later frame per clip must come back the same after a resume (fake data: fixed per clip)
    "sigreg+idm+slow+prog": ["aux_loss=idm", "streams.slow.enabled=true", "streams.prog.enabled=true"],
    "ema_target": ["anti_collapse=ema_target"],
    # dreaming while awake: clips of history + 3 frames, one-step windows + dream loss
    "sigreg+idm+slow+roll3": ["aux_loss=idm", "streams.slow.enabled=true", "rollout.k=3"],
    "ema_target+roll3": ["anti_collapse=ema_target", "rollout.k=3"],
    "sigreg+idm+sur": ["aux_loss=idm", "sur.enabled=true", "sur.m=0.5", "sur.check_every=0"],
    # every slot counts as unfit, so resets really fire before and after the crash
    "sigreg+idm+sur+evo": ["aux_loss=idm", "sur.enabled=true", "sur.m=0.5", "sur.check_every=0",
                           "evo.enabled=true", "evo.min_skill=-1e9", "evo.noise_frac=1e6", "evo.patience=2",
                           "evo.interval=1", "evo.cooldown=3", "evo.stop_frac=1.0"],
    "sigreg+idm+evoveto": ["aux_loss=idm", "evo.enabled=true", "evo.min_skill=-1e9", "evo.noise_frac=1e6",
                           "evo.patience=2", "evo.interval=1", "evo.cooldown=3", "evo.stop_frac=1.0",
                           "evo.dream_veto=true", "evo.veto_frac=1.0"],
    # evo's own judge on plain SIGReg: its weights and AdamW state must resume too
    # competitive evo (unique fitness, rank selection, residual rebirth): moments and gate must resume
    "sigreg+idm+evocomp": ["aux_loss=idm", "evo.enabled=true", "evo.fitness=unique", "evo.select=rank",
                           "evo.rebirth=residual", "evo.min_skill=-1e9", "evo.patience=1", "evo.period=1",
                           "evo.rank_k=1", "evo.cooldown=3", "evo.stop_frac=1.0"],
    "sigreg+evodjcomp": ["evo.enabled=true", "evo.detach_judge=true", "evo.fitness=unique", "evo.select=rank",
                         "evo.rebirth=residual", "evo.min_skill=-1e9", "evo.patience=1", "evo.period=1",
                         "evo.rank_k=1", "evo.cooldown=3", "evo.stop_frac=1.0"],
    # span rebirth + oldest-first: born steps, gate and pending follow-ups must resume
    "sigreg+evodjspan": ["evo.enabled=true", "evo.detach_judge=true", "evo.select=oldest", "evo.rebirth=span",
                         "evo.min_skill=-1e9", "evo.patience=1", "evo.period=1", "evo.rank_k=1",
                         "evo.cooldown=3", "evo.stop_frac=1.0", "evo.followup=2"],
    "sigreg+evodj": ["evo.enabled=true", "evo.detach_judge=true", "evo.min_skill=-1e9", "evo.noise_frac=1e6",
                     "evo.patience=2", "evo.interval=1", "evo.cooldown=3", "evo.stop_frac=1.0"],
}


def cfg_for(smoke_cfg, arm, *extra):
    return smoke_cfg("trainer.epochs=2", "trainer.max_steps=null", "resume=true",
                     "checkpoint.every_steps=2", "checkpoint.every_minutes=null", *ARMS[arm], *extra)


def train_losses(run_dir):
    """Per-step training loss; after a resume the re-run steps' rows replace the old ones."""
    df = pd.read_csv(run_dir / "train.csv")
    return df.drop_duplicates("step", keep="last").set_index("step")["loss"]


def assert_same_run(a: Trainer, b: Trainer):
    assert a.step == b.step == 12
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    for (n, p), (_, q) in zip(a.terms.state_dict().items(), b.terms.state_dict().items()):
        torch.testing.assert_close(p, q, rtol=0, atol=0, equal_nan=True, msg=n)
    pd.testing.assert_series_equal(train_losses(a.run_dir), train_losses(b.run_dir), rtol=0, atol=0)


@pytest.mark.parametrize("arm", list(ARMS))
def test_mid_epoch_crash_resumes_exactly(arm, smoke_cfg, fake, tmp_path):
    cfg = cfg_for(smoke_cfg, arm)
    if "prog" in arm:
        fake = lambda f=fake: f(later=True)  # noqa: E731
    if "roll3" in arm:
        fake = lambda f=fake: f(t=6)  # noqa: E731
    full = Trainer(cfg, data=fake(), run_dir=tmp_path / "full")
    full.fit()

    class Crash(Trainer):
        def train_step(self, batch):
            if self.step == 9:  # mid epoch 2; last save was after step 8
                raise KeyboardInterrupt
            return super().train_step(batch)

    with pytest.raises(KeyboardInterrupt):
        Crash(cfg, data=fake(), run_dir=tmp_path / "resumed").fit()
    s = torch.load(tmp_path / "resumed" / "checkpoints" / "resume.pt", weights_only=False)
    assert (s["step"], s["epoch"], s["batch_in_epoch"]) == (8, 1, 2)
    if "sur" in arm:
        assert s["term_generators"], "SUR's slot generator must be saved"

    if "evo" in arm:
        evo = next(i for i, t in enumerate(full.terms) if t.name == "evo")
        assert 0 < s["terms"][f"{evo}.resets"].sum() < full.terms[evo].resets.sum()
        if "veto" in arm:
            assert 0 < s["terms"][f"{evo}.spared"].sum() < full.terms[evo].spared.sum()

    resumed = Trainer(cfg, data=fake(), run_dir=tmp_path / "resumed")
    resumed.fit()
    assert_same_run(full, resumed)


def test_sigterm_saves_and_resumes_exactly(smoke_cfg, fake, tmp_path):
    cfg = cfg_for(smoke_cfg, "sigreg+idm+sur", "checkpoint.every_steps=null")
    full = Trainer(cfg, data=fake(), run_dir=tmp_path / "full")
    full.fit()

    class Reclaimed(Trainer):
        def train_step(self, batch):
            out = super().train_step(batch)
            if self.step == 3:
                os.kill(os.getpid(), signal.SIGTERM)  # what a spot reclaim / shutdown sends
            return out

    with pytest.raises(SystemExit):
        Reclaimed(cfg, data=fake(), run_dir=tmp_path / "resumed").fit()
    s = torch.load(tmp_path / "resumed" / "checkpoints" / "resume.pt", weights_only=False)
    assert (s["step"], s["batch_in_epoch"]) == (3, 3)
    assert signal.getsignal(signal.SIGTERM) is not None

    resumed = Trainer(cfg, data=fake(), run_dir=tmp_path / "resumed")
    resumed.fit()
    assert_same_run(full, resumed)


def test_time_based_save(smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg("trainer.epochs=1", "trainer.max_steps=null", "checkpoint.every_minutes=1e-9",
                    "checkpoint.every_epochs=100")
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path)

    saves = []
    orig = tr.save
    tr.save = lambda mid_epoch=False: (saves.append((tr.step, mid_epoch)), orig(mid_epoch))
    tr.fit()
    assert [st for st, mid in saves if mid] == [1, 2, 3, 4, 5]  # every step (tiny interval); not after the last
    assert saves[-1] == (6, False)                               # end of training: full save


def test_epoch_sampler_order_depends_only_on_seed_and_epoch():
    a, b = EpochSampler(50, seed=3), EpochSampler(50, seed=3)
    for e in [0, 1, 2]:
        a.set_epoch(e)
        list(a)  # a has a history; b doesn't
    a.set_epoch(2)
    b.set_epoch(2)
    assert list(a) == list(b)
    b.set_epoch(1)
    assert list(b) != list(a)
    full = list(b)
    b.set_epoch(1, skip=20)
    assert list(b) == full[20:]
    c = EpochSampler(50, seed=4)
    c.set_epoch(1)
    assert list(c) != full


def test_persistent_workers_resume_sees_same_batches(fake):
    """A long-running loader with persistent workers and a fresh one (after a
    restart) give the same epoch-2 batches."""
    from conftest import FakeClips
    from jepa_research.data import train_loader

    def loader():
        return train_loader(FakeClips(24, 0), 0, batch_size=4, num_workers=2, persistent_workers=True)

    long = loader()
    for e in range(2):
        long.sampler.set_epoch(e)
        got = [b["pixels"].sum().item() for b in long]
    fresh = loader()
    fresh.sampler.set_epoch(1)
    assert [b["pixels"].sum().item() for b in fresh] == got
