"""I19 consolidate: a slow weight average kept beside the fast model (jepa_research.consolidate).

Fake data: 24 train clips, batch 4 = 6 steps/epoch."""
import json
import subprocess

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research.consolidate import Consolidator, export
from jepa_research.evaluation import arm_and_seed, load_model, pick_checkpoint
from jepa_research.lewm import REPO_ROOT
from jepa_research.train import Trainer

ON = ["consolidate.enabled=true", "consolidate.start_step=2", "consolidate.decay=0.5", "consolidate.bn_every=2"]
TWO_EPOCHS = ["trainer.epochs=2", "trainer.max_steps=null"]


def fit(smoke_cfg, fake, run_dir, *overrides, t=None):
    cfg = smoke_cfg(*TWO_EPOCHS, *overrides)
    tr = Trainer(cfg, data=fake(t=t) if t else fake(), run_dir=run_dir)
    tr.fit()
    return tr


@pytest.mark.parametrize("extra", [[], ["aux_loss=idm", "rollout.k=3"], ["anti_collapse=ema_target"],
                                   ["aux_loss=idm", "streams.slow.enabled=true"]])
def test_off_is_identical_and_the_fast_run_is_untouched_when_on(smoke_cfg, fake, tmp_path, extra):
    """Off: no derived folder, no resume entry, run name unchanged. On: the fast model (and the
    loss curve) is bit-for-bit the run without consolidation, across an epoch end (val loader +
    derived save) and with rollout.k / ema_target / streams."""
    t = 6 if "rollout.k=3" in extra else None
    off = fit(smoke_cfg, fake, tmp_path / "off", *extra, t=t)
    on = fit(smoke_cfg, fake, tmp_path / "on", *extra, *ON, "consolidate.what=both", t=t)
    assert off.cons is None and not (tmp_path / "off" / "derived").exists()
    assert "consolidate" not in torch.load(tmp_path / "off/checkpoints/resume.pt", weights_only=False)
    assert off.cfg.run_name == on.cfg.run_name  # rides along: no suffix
    for k, v in off.model.state_dict().items():
        assert torch.equal(v, on.model.state_dict()[k]), k
    a, b = pd.read_csv(tmp_path / "off/train.csv"), pd.read_csv(tmp_path / "on/train.csv")
    assert a["loss"].tolist() == b["loss"].tolist()
    assert sorted(p.name for p in (tmp_path / "on" / "derived").iterdir()) == ["on-cons", "on-conspred"]


def test_ema_math_start_and_parts(smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg("consolidate.enabled=true", "consolidate.start_step=2", "consolidate.decay=0.75",
                    "consolidate.bn_every=0", "consolidate.what=both")
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path)
    fast, cons = tr.model, tr.cons
    full, pred = cons.averages
    assert (full.kind, pred.kind) == ("cons", "conspred")
    assert not any(n.startswith(("encoder.", "projector.")) for n in pred.names)
    assert set(full.names) == {n for n, _ in fast.named_parameters()}

    def bump(c):
        with torch.no_grad():
            for p in fast.parameters():
                p.fill_(c)

    bump(1.0)
    cons.after_step(fast, 1, None, torch.autocast("cpu", enabled=False))  # before the start: nothing
    assert not cons.started
    bump(2.0)
    cons.after_step(fast, 2, None, torch.autocast("cpu", enabled=False))  # start: copy of the fast weights
    assert cons.started and cons.n_updates == 0
    bump(6.0)
    cons.after_step(fast, 3, None, torch.autocast("cpu", enabled=False))  # 0.75 * 2 + 0.25 * 6 = 3
    assert cons.n_updates == 1
    cons.ready(fast)
    for n, p in full.model.named_parameters():
        assert torch.allclose(p, torch.full_like(p, 3.0)), n
    for n, p in pred.model.named_parameters():  # encoder/projector fast (6), the rest averaged (3)
        want = 6.0 if n.startswith(("encoder.", "projector.")) else 3.0
        assert torch.allclose(p, torch.full_like(p, want)), n
    assert all(not p.requires_grad for a in cons.averages for p in a.model.parameters())


def test_bn_refresh_fits_the_average_and_leaves_the_fast_model_alone(smoke_cfg, fake, tmp_path):
    tr = Trainer(smoke_cfg("consolidate.enabled=true", "consolidate.start_step=1", "consolidate.decay=0.5",
                           "consolidate.what=both"), data=fake(), run_dir=tmp_path)
    batch = tr.to_device(next(iter(tr.data.train)))
    full, pred = tr.cons.averages
    with torch.no_grad():  # make the copies differ from the fast model
        for a in tr.cons.averages:
            for p in a.model.parameters():
                p.mul_(1.5)
    tr.cons.started = True
    fast_before = {k: v.clone() for k, v in tr.model.state_dict().items()}
    stats = lambda m: {k: v.clone() for k, v in m.state_dict().items() if "running" in k}  # noqa: E731
    full_before = stats(full.model)
    tr.cons.after_step(tr.model, 1, batch, tr.autocast(), tr.ema)
    for k, v in tr.model.state_dict().items():
        assert torch.equal(v, fast_before[k]), k
    assert any(not torch.equal(v, full_before[k]) for k, v in stats(full.model).items())
    assert full.bn_names == {"projector.net.1", "pred_proj.net.1"} and pred.bn_names == {"pred_proj.net.1"}
    for k, v in stats(pred.model).items():  # the fast projector's statistics, copied
        if k.startswith("projector."):
            assert torch.equal(v, tr.model.state_dict()[k]), k
    assert not full.model.training and not any(m.training for m in full.model.modules())


def test_derived_folder_is_a_run_the_eval_loads(smoke_cfg, fake, tmp_path):
    tr = fit(smoke_cfg, fake, tmp_path / "cube-sigreg-idm-s0", "aux_loss=idm", *ON)
    name = f"{tr.cfg.run_name}-cons"
    d = tmp_path / "cube-sigreg-idm-s0" / "derived" / "cube-sigreg-idm-s0-cons"
    ck = pick_checkpoint(d)
    assert ck.name == "weights_epoch_2.pt" and (d / "checkpoints/weights_epoch_1.pt").exists()
    model, info = load_model(ck)  # the eval's loader
    assert info["epoch"] == 2
    for k, v in model.state_dict().items():
        assert torch.equal(v, tr.cons.averages[0].model.state_dict()[k]), k
    assert any(not torch.equal(v, tr.model.state_dict()[k]) for k, v in model.state_dict().items())
    cfg = OmegaConf.load(d / "config.yaml")
    src = OmegaConf.load(tmp_path / "cube-sigreg-idm-s0" / "config.yaml")
    assert cfg.run_name == name and cfg.consolidated.source_run == tr.cfg.run_name
    assert cfg.consolidated.n_updates == tr.step - 2 and cfg.consolidated.what == "all"
    for key in ("history_size", "num_preds", "img_size", "data", "model"):
        assert cfg[key] == src[key]
    assert arm_and_seed(name) == (name, None)  # its own arm, no seed; eval_summary's derived_runs pairs it
    val = pd.read_csv(d / "val.csv")
    assert val["epoch"].tolist() == [1, 2] and {"pred_loss", "z_eff_rank", "n_updates"} <= set(val.columns)
    assert json.loads((d / "checkpoints/config.json").read_text()) == \
        json.loads((tmp_path / "cube-sigreg-idm-s0/checkpoints/config.json").read_text())


def test_export_marks_done_only_after_the_source(smoke_cfg, fake, tmp_path):
    run = tmp_path / "outputs" / "r-s0"
    fit(smoke_cfg, fake, run, *ON)
    (out,) = export(run)
    assert out == tmp_path / "outputs" / "r-s0-cons"
    assert (out / "checkpoints/weights_epoch_2.pt").exists() and not (out / "DONE").exists()
    (run / "DONE").touch()
    (out,) = export(run)
    assert (out / "DONE").exists()


def test_train_sh_finish_copies_derived_and_marks_done(tmp_path):
    """The loop train.sh finish runs, on a fake outputs folder (no AWS)."""
    text = (REPO_ROOT / "scripts/aws/train.sh").read_text()
    loop = text[text.index('  for d in "$REPO/outputs/$run/derived/$run"-*/; do'):]
    loop = loop[:loop.index("  done\n") + len("  done\n")]
    run = "cube-sigreg-idm-s0"
    d = tmp_path / "outputs" / run / "derived" / f"{run}-cons" / "checkpoints"
    d.mkdir(parents=True)
    (d / "weights_epoch_5.pt").write_text("w")
    (tmp_path / "outputs" / run / "derived" / "other-s1-cons").mkdir()  # not this run's: ignored
    subprocess.run(["bash", "-c", f'REPO="{tmp_path}"; run={run}\n{loop}'], check=True)
    out = tmp_path / "outputs" / f"{run}-cons"
    assert (out / "DONE").exists() and (out / "checkpoints/weights_epoch_5.pt").read_text() == "w"
    assert not (tmp_path / "outputs" / "other-s1-cons").exists()


def test_resume_mid_epoch_equals_never_stopping(smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg(*TWO_EPOCHS, *ON, "consolidate.what=both", "resume=true", "checkpoint.every_steps=2",
                    "checkpoint.every_minutes=null")
    full = Trainer(cfg, data=fake(), run_dir=tmp_path / "full")
    full.fit()

    class Crash(Trainer):
        def train_step(self, batch):
            if self.step == 9:  # mid epoch 2; last save after step 8
                raise KeyboardInterrupt
            return super().train_step(batch)

    with pytest.raises(KeyboardInterrupt):
        Crash(cfg, data=fake(), run_dir=tmp_path / "resumed").fit()
    assert torch.load(tmp_path / "resumed/checkpoints/resume.pt", weights_only=False)["consolidate"]["n_updates"] == 6
    resumed = Trainer(cfg, data=fake(), run_dir=tmp_path / "resumed")
    resumed.fit()
    assert resumed.cons.n_updates == full.cons.n_updates == 10
    for a, b in zip(full.cons.averages, resumed.cons.averages):
        for k, v in a.model.state_dict().items():
            assert torch.equal(v, b.model.state_dict()[k]), (a.kind, k)
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / f"full/derived/full-{a.kind}/val.csv"),
                                      pd.read_csv(tmp_path / f"resumed/derived/resumed-{a.kind}/val.csv"))


def test_bad_settings_are_refused(smoke_cfg, fake, tmp_path):
    for bad, msg in (("consolidate.what=encoder", "what must be"), ("consolidate.decay=1.0", "decay must be"),
                     ("consolidate.start_step=99", "not inside training")):
        with pytest.raises(ValueError, match=msg):
            Trainer(smoke_cfg("consolidate.enabled=true", bad), data=fake(), run_dir=tmp_path)


def test_a_model_that_changes_shape_is_refused(smoke_cfg, fake, tmp_path):
    tr = Trainer(smoke_cfg("consolidate.enabled=true", "consolidate.start_step=0"), data=fake(), run_dir=tmp_path)
    tr.model.extra_gate = torch.nn.Linear(2, 2)  # a feature adding a module after the copy was made
    with pytest.raises(RuntimeError, match="parameters changed"):
        tr.cons.after_step(tr.model, 1, None, tr.autocast())
