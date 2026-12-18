"""Dreaming while awake: rollout.k > 1 adds a multi-step dream loss during training."""
import numpy as np
import pytest
import torch

from jepa_research.data import build_data, episode_split, load_dataset
from jepa_research.evaluation import open_loop
from jepa_research.train import Trainer, _PlannerNorm, compute_losses, jepa_forward, load_config
from conftest import SMOKE

H = 3


def test_off_by_default_and_names(smoke_cfg):
    cfg = smoke_cfg()
    assert cfg.rollout.k == 1 and "roll" not in cfg.run_name
    assert smoke_cfg("aux_loss=idm", "rollout.k=3").run_name.endswith("-sigreg-idm-roll3-s0")
    assert smoke_cfg("aux_loss=idm", "streams.slow.enabled=true", "rollout.k=3").run_name.endswith("-idm-slow-roll3-s0")


def test_off_logs_nothing_new(smoke_cfg, fake):
    tr = Trainer(smoke_cfg(), data=fake())
    _, logs = compute_losses(tr.model, list(tr.terms), tr.to_device(next(iter(tr.data.train))), tr.cfg)
    assert not any(k.startswith("rollout") for k in logs)


@pytest.mark.parametrize("bad,match", [("sur.enabled=true", "SUR"), ("evo.enabled=true", "evo"),
                                       ("surprise.enabled=true", "surprise"), ("num_preds=2", "num_preds")])
def test_refuses_what_it_does_not_support(bad, match, smoke_cfg, fake):
    extra = ["aux_loss=idm"] if "evo" in bad else []
    with pytest.raises(ValueError, match=match):
        Trainer(smoke_cfg("rollout.k=3", bad, *extra), data=fake(t=H + 3))


def test_windows_and_dream_are_what_they_should_be(smoke_cfg, fake):
    """Eval mode (BatchNorm fixed), so stacked and separate predictor calls agree exactly."""
    k = 3
    tr = Trainer(smoke_cfg("rollout.k=3", "aux_loss=idm"), data=fake(t=H + k))
    m = tr.model.eval()
    batch = tr.to_device(next(iter(tr.data.train)))
    fwd, pred_loss = jepa_forward(m, batch, tr.cfg)
    z, a = fwd.emb, fwd.act_emb
    # one-step loss: the ordinary loss on each of the k windows
    per_window = [(m.predict(z[:, w:w + H], a[:, w:w + H]) - z[:, w + 1:w + H + 1]).pow(2).mean() for w in range(k)]
    torch.testing.assert_close(pred_loss, torch.stack(per_window).mean())
    # window 0 is exactly the k = 1 forward on the first H + 1 frames (what IDM's predictor term reads)
    first = {"pixels": batch["pixels"][:, :H + 1], "action": batch["action"][:, :H + 1]}
    f1, p1 = jepa_forward(m, first, smoke_cfg("aux_loss=idm"))
    torch.testing.assert_close(fwd.pred_emb, f1.pred_emb)
    torch.testing.assert_close(fwd.tgt_emb, f1.tgt_emb)
    torch.testing.assert_close(p1, per_window[0])
    # dream: the eval's open loop, steps 2..k
    with _PlannerNorm(m):
        guess = open_loop(m, z, a, H, k)
    want = (guess[:, 1:] - z[:, H + 1:H + k]).pow(2).mean(dim=(0, 2))
    torch.testing.assert_close(fwd.extra["rollout_steps"], want)
    torch.testing.assert_close(fwd.extra["rollout_loss"].detach(), want.mean())


def test_dream_feeds_back_and_uses_running_stats_in_training(smoke_cfg, fake):
    tr = Trainer(smoke_cfg("rollout.k=3"), data=fake(t=H + 3))
    tr.model.train()
    batch = tr.to_device(next(iter(tr.data.train)))
    bn = next(b for b in tr.model.pred_proj.modules() if isinstance(b, torch.nn.BatchNorm1d))
    fwd, _ = jepa_forward(tr.model, batch, tr.cfg)
    stats = bn.running_mean.clone()
    with _PlannerNorm(tr.model):  # the same dream again: running stats used, not updated
        guess = open_loop(tr.model, fwd.emb, fwd.act_emb, H, 3)
    assert torch.equal(bn.running_mean, stats) and bn.training
    torch.testing.assert_close(fwd.extra["rollout_steps"],
                               (guess[:, 1:] - fwd.emb[:, H + 1:H + 3]).pow(2).mean(dim=(0, 2)).detach())
    # targets keep their gradient, as the one-step loss's do under SIGReg (frames H+1.. are only targets)
    gz = torch.autograd.grad(fwd.extra["rollout_loss"], fwd.emb, retain_graph=True)[0]
    assert gz[:, H + 1:].abs().sum() > 0 and gz[:, :H].abs().sum() > 0 and gz[:, H].abs().sum() == 0
    # the step-3 error reaches the encoder through the fed-back guesses and the real notes
    g = torch.autograd.grad(fwd.extra["rollout_loss"], next(tr.model.encoder.parameters()), allow_unused=True)[0]
    assert g is not None and g.abs().sum() > 0


def test_training_logs_and_weight(smoke_cfg, fake, tmp_path):
    import pandas as pd

    tr = Trainer(smoke_cfg("rollout.k=3", "aux_loss=idm", "streams.slow.enabled=true", "trainer.max_steps=2"),
                 data=fake(t=H + 3), run_dir=tmp_path)
    tr.fit()
    df = pd.read_csv(tmp_path / "train.csv")
    assert {"rollout/loss", "rollout/mse_k2", "rollout/mse_k3", "idm/enc_loss", "slow/slowness"} <= set(df.columns)
    batch = tr.to_device(next(iter(tr.data.train)))
    tr.model.eval()  # BatchNorm fixed; SIGReg's random directions re-seeded: the two calls differ only by the weight
    torch.manual_seed(0)
    a = compute_losses(tr.model, list(tr.terms), batch, tr.cfg)
    w, tr.cfg.rollout.weight = tr.cfg.rollout.weight, 0.0
    torch.manual_seed(0)
    b = compute_losses(tr.model, list(tr.terms), batch, tr.cfg)
    torch.testing.assert_close(a[0] - b[0], w * a[1]["rollout/loss"], rtol=1e-4, atol=1e-6)


def test_held_out_split_is_the_ordinary_one_and_prog_follows_the_new_last_frame(tmp_path):
    from test_frame_reader import make_h5

    # episodes 1 and 4 are long enough for 4-frame clips (10 rows at frameskip 3) but not 6-frame ones (16)
    path = make_h5(tmp_path / "d.h5", ep_lens=(37, 12, 50, 23, 14, 64, 30, 41, 26, 33))
    ov = [SMOKE, f"data.dataset.name={path}", "data.dataset.frameskip=3", "data.dataset.keys_to_load=[pixels,action,proprio]",
          "data.dataset.keys_to_cache=[action]", "img_size=32", "data.train_split=0.6", "data.val_clips=null"]
    short_cfg = load_config(ov)
    short = np.asarray(load_dataset(short_cfg).clip_indices)[:, 0]
    _, vi, _, _ = episode_split(short, 0.6, short_cfg.data_seed)
    held = set(np.unique(short[vi]))
    cfg = load_config([*ov, "rollout.k=3", "streams.prog.enabled=true", "streams.prog.max_ahead=3"])
    data = build_data(cfg)
    for loader, inside in ((data.train, False), (data.val, True)):
        ds = loader.dataset
        eps = set(np.asarray(ds.dataset.clip_indices)[ds.indices, 0])
        assert (eps <= held) if inside else not (eps & held)
    clips = data.train.dataset.dataset
    assert clips.num_steps == H + 3
    item = clips[0]
    assert item["pixels"].shape[0] == H + 3
    assert item["later_dt"] >= H + 3 - 1  # after the clip's new last frame (or at it, at an episode end)
