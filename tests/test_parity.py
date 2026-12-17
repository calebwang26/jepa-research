"""Our plain loop must train exactly like LeWM's Lightning code.

The risk of writing our own loop: a small difference (learning-rate schedule,
bf16 handling, gradient clipping, optimizer settings) would make our "LeWM
baseline" quietly train differently from LeWM's. These tests run LeWM's real
code path (its lejepa_forward inside stable_pretraining + Lightning, configured
as in third_party/le-wm/train.py) next to ours, from the same starting weights
on the same batches, and require the same losses, learning rates and weights.
"""

from __future__ import annotations

import copy
from functools import partial

import pytest
import torch
from omegaconf import OmegaConf

from jepa_research.lewm import LEWM_DIR, ensure_importable
from jepa_research.train import BASE_CONFIG, Trainer, lr_factor

LEWM_TRAIN_YAML = LEWM_DIR / "config" / "train" / "lewm.yaml"


def test_base_config_matches_lewm():
    """Our defaults are LeWM's defaults, read from LeWM's own config file."""
    lewm = OmegaConf.load(LEWM_TRAIN_YAML)
    ours = OmegaConf.load(BASE_CONFIG)
    pairs = {
        "lr": (ours.optimizer.lr, lewm.optimizer.lr),
        "weight_decay": (ours.optimizer.weight_decay, lewm.optimizer.weight_decay),
        "sigreg.weight": (ours.sigreg.weight, lewm.loss.sigreg.weight),
        "sigreg.knots": (ours.sigreg.knots, lewm.loss.sigreg.kwargs.knots),
        "sigreg.num_proj": (ours.sigreg.num_proj, lewm.loss.sigreg.kwargs.num_proj),
        "grad_clip": (ours.trainer.grad_clip, lewm.trainer.gradient_clip_val),
        "precision": (ours.trainer.precision, lewm.trainer.precision),
        "epochs": (ours.trainer.epochs, lewm.trainer.max_epochs),
        "batch_size": (ours.loader.batch_size, lewm.loader.batch_size),
        "history_size": (ours.history_size, lewm.history_size),
        "num_preds": (ours.num_preds, lewm.num_preds),
        "img_size": (ours.img_size, lewm.img_size),
        "embed_dim": (ours.embed_dim, lewm.embed_dim),
    }
    for name, (a, b) in pairs.items():
        assert float(a) == float(b) if isinstance(b, (int, float)) else a == b, f"{name}: ours {a} vs LeWM {b}"
    assert OmegaConf.load(LEWM_DIR / "config/train/data/ogb.yaml").dataset.frameskip == 5


def test_lr_schedule_matches_stable_pretraining():
    from stable_pretraining.optim.lr_scheduler import LinearWarmupCosineAnnealingLR

    for total in (3, 37, 1000):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=5e-5)
        # the defaults stable_pretraining fills in for LeWM's {"type": "LinearWarmupCosineAnnealingLR"}
        ref = LinearWarmupCosineAnnealingLR(opt, warmup_steps=max(1, int(0.01 * total)), max_steps=total)
        for step in range(total):
            assert opt.param_groups[0]["lr"] == pytest.approx(5e-5 * lr_factor(step, total), abs=1e-15)
            opt.step()
            ref.step()


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_training_steps_match_lewm_lightning(smoke_cfg, fake, precision):
    import lightning as pl
    import stable_pretraining as spt

    ensure_importable()
    from module import SIGReg
    from train import lejepa_forward  # LeWM's own loss function

    cfg = smoke_cfg(f"trainer.precision={precision}", "trainer.max_steps=null", "anti_collapse=sigreg")
    data = fake(n_train=20, shuffle=False)  # 5 batches, same order for both
    ours = Trainer(cfg, data=data, run_dir="/dev/null")
    theirs_model = copy.deepcopy(ours.model)

    # --- LeWM's path: settings from LeWM's own config file, built as in its train.py --
    lewm = OmegaConf.load(LEWM_TRAIN_YAML)
    lewm.loss.sigreg.kwargs.num_proj = cfg.sigreg.num_proj  # test size; same on both sides
    module = spt.Module(
        model=theirs_model,
        sigreg=SIGReg(**lewm.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=lewm),
        optim={"model_opt": {
            "modules": "model",
            "optimizer": dict(lewm.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        }},
    )
    theirs_loss, theirs_lr = [], []

    class Record(pl.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            torch.manual_seed(1000 + batch_idx)  # same randomness (SIGReg projections) both sides
            theirs_lr.append(trainer.optimizers[0].param_groups[0]["lr"])

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            theirs_loss.append(outputs["loss"].detach().float().item())

    trainer = pl.Trainer(
        max_epochs=1, accelerator="cpu", devices=1,
        precision=lewm.trainer.precision if precision == "bf16" else "32-true",
        gradient_clip_val=lewm.trainer.gradient_clip_val, logger=False, enable_checkpointing=False,
        num_sanity_val_steps=0, limit_val_batches=0, callbacks=[Record()],
        enable_progress_bar=False, enable_model_summary=False,
    )
    # What spt.Manager does before fitting (stable_pretraining/manager.py): Lightning
    # refuses to clip under manual optimization, so the value is moved to a field
    # stable_pretraining's own training_step reads and applies via clip_gradients().
    trainer.gradient_clip_val_ = trainer.gradient_clip_val
    trainer.gradient_clip_algorithm_ = trainer.gradient_clip_algorithm
    trainer.gradient_clip_val = None
    trainer.fit(module, train_dataloaders=data.train)

    # --- our path ------------------------------------------------------------------
    ours_loss, ours_lr = [], []
    for i, batch in enumerate(data.train):
        torch.manual_seed(1000 + i)
        logs = ours.train_step(batch)
        ours_loss.append(float(logs["loss"]))
        ours_lr.append(logs["lr"])

    assert len(ours_loss) == len(theirs_loss) == 5
    assert ours_lr == pytest.approx(theirs_lr, abs=1e-15)
    assert ours_loss == pytest.approx(theirs_loss, rel=1e-5, abs=1e-6)
    for (name, p_ours), p_theirs in zip(ours.model.named_parameters(), theirs_model.parameters()):
        torch.testing.assert_close(p_ours, p_theirs, rtol=1e-5, atol=1e-6, msg=lambda m: f"{name}: {m}")


def test_checkpoint_loads_with_lewm_loader(smoke_cfg, fake, tmp_path):
    """Our weights_epoch_N.pt + config.json load with stable-worldmodel's
    load_pretrained (what LeWM's eval uses) and give the same notes."""
    from stable_worldmodel.wm.utils import load_pretrained

    tr = Trainer(smoke_cfg(), data=fake(), run_dir=tmp_path)
    tr.epoch = 1
    tr.save()
    loaded = load_pretrained(str(tr.ckpt_dir / "weights_epoch_1.pt")).eval()
    tr.model.eval()
    batch = next(iter(tr.data.val))
    with torch.no_grad():
        a = tr.model.encode(dict(batch))["emb"]
        b = loaded.encode(dict(batch))["emb"]
    torch.testing.assert_close(a, b)


def test_resume_reproduces_uninterrupted_run(smoke_cfg, fake, tmp_path):
    """Stop after epoch 1, restart from resume.pt, finish: same weights as never stopping."""
    cfg = smoke_cfg("trainer.epochs=2", "trainer.max_steps=null", "resume=true", "anti_collapse=sigreg")

    full = Trainer(cfg, data=fake(), run_dir=tmp_path / "full")
    full.fit()

    class Crash(Trainer):
        def validate(self):
            if self.epoch == 2:
                raise KeyboardInterrupt  # simulated crash during epoch 2's validation
            return super().validate()

    with pytest.raises(KeyboardInterrupt):
        Crash(cfg, data=fake(), run_dir=tmp_path / "resumed").fit()
    resumed = Trainer(cfg, data=fake(), run_dir=tmp_path / "resumed")
    resumed.fit()

    assert resumed.step == full.step
    for p_a, p_b in zip(full.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(p_a, p_b)
