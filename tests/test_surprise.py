"""I02 real-surprise clip weights (src/jepa_research/surprise.py)."""
import h5py
import hdf5plugin
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research.data import build_data, load_dataset
from jepa_research.surprise import (
    WeightedClips,
    clip_scores,
    clip_weights,
    step_change_magnitude,
    weighted_pred_loss,
)
from jepa_research.train import Trainer, compute_losses, load_config

from test_frame_reader import SMOKE, cfg_for, make_h5


def test_step_changes_ignore_episode_boundaries_and_quat_sign():
    # two episodes of 3 steps; object jumps by 100 between episodes (a reset, not motion)
    pos = np.array([[0.0], [1.0], [1.0], [100.0], [100.0], [102.0]])
    q = np.array([[1.0, 0, 0, 0]] * 6)
    q[2] *= -1  # same rotation, opposite sign
    mag = step_change_magnitude({"obj_pos": pos, "obj_quat": q}, ep_offsets=np.array([0, 3]))
    # raw within-episode steps: 1, 0, (boundary), 0, 2 -> std of [1,0,0,2]
    s = np.std([1.0, 0.0, 0.0, 2.0])
    np.testing.assert_allclose(mag, [1 / s, 0, 0, 0, 2 / s])


def test_clip_scores_sum_steps_inside_each_clip():
    mag = np.array([1.0, 2.0, 0.0, 5.0, 1.0])  # steps of a 6-row file, one episode
    clips = [(0, 0), (0, 1), (0, 2)]  # span 4 -> 3 steps each
    np.testing.assert_allclose(clip_scores(mag, np.array([0]), clips, span=4), [3.0, 7.0, 6.0])


def test_clip_weights_formula():
    scores = np.array([0.0, 1.0, 2.0, 10.0])
    w = clip_weights(scores, boost=4.0, ref_quantile=0.5)  # q = 1.5
    np.testing.assert_allclose(w, [1.0, 1 + 4 / 1.5, 5.0, 5.0], rtol=1e-6)
    assert (clip_weights(np.zeros(5), 4.0) == 1).all()  # nothing changes: no reweighting


def test_weighted_loss_equals_plain_loss_for_equal_weights():
    p, t = torch.randn(6, 1, 8), torch.randn(6, 1, 8)
    plain = (p - t).pow(2).mean()
    torch.testing.assert_close(weighted_pred_loss(p, t, torch.full((6,), 3.0)), plain)
    w = torch.tensor([1.0, 1, 1, 1, 1, 5])
    manual = ((p - t).pow(2).mean((1, 2)) * w / w.mean()).mean()
    torch.testing.assert_close(weighted_pred_loss(p, t, w), manual)


MOVING = (1, 4, 7)


def make_moving_h5(path):
    """Episodes 1, 4, 7 of 10 have an object that moves; the others are static."""
    make_h5(path, ep_lens=(30,) * 10)
    n = 300
    obj = np.zeros((n, 3))
    for ep in MOVING:
        obj[30 * ep : 30 * ep + 30, 0] = np.linspace(0, 5, 30)  # moves throughout the episode
    quat = np.tile([1.0, 0, 0, 0], (n, 1))
    with h5py.File(path, "a") as f:
        f.create_dataset("obj_pos", data=obj)
        f.create_dataset("obj_quat", data=quat)
    return path


def surprise_cfg(path, reader="frames", *extra):
    return OmegaConf.merge(
        cfg_for(path, reader),
        OmegaConf.from_dotlist(["surprise.enabled=true", "surprise.columns=[obj_pos,obj_quat]", *extra]),
    )


@pytest.mark.parametrize("reader", ["frames", "swm"])
def test_dataset_items_carry_their_clip_weight(tmp_path, reader):
    path = make_moving_h5(tmp_path / "d.h5")
    ds = load_dataset(surprise_cfg(path, reader))
    assert isinstance(ds, WeightedClips)
    eps = np.array([e for e, _ in ds.clip_indices])
    w = np.array([ds[i]["clip_weight"].item() for i in range(len(ds))])
    moving = np.isin(eps, MOVING)
    assert (w[moving] == 5.0).all()  # moving episodes: max weight
    assert (w[~moving] == 1.0).all()  # static episodes: weight 1
    plain = load_dataset(cfg_for(path, reader))
    a, b = ds[5], plain[5]
    assert set(a) - set(b) == {"clip_weight"}
    for k in b:
        assert torch.equal(torch.nan_to_num(a[k]), torch.nan_to_num(b[k])), k


def test_off_by_default_changes_nothing(tmp_path):
    cfg = cfg_for(make_moving_h5(tmp_path / "d.h5"), "frames")
    assert not cfg.surprise.enabled
    assert "clip_weight" not in load_dataset(cfg)[0]
    assert "-rs" not in cfg.run_name
    assert load_config([SMOKE, "surprise.enabled=true", "surprise.columns=[x]"]).run_name.endswith("-rs-s0")


def test_enabled_without_columns_fails_clearly(tmp_path):
    with pytest.raises(ValueError, match="surprise.columns"):
        load_dataset(OmegaConf.merge(cfg_for(make_moving_h5(tmp_path / "d.h5"), "frames"),
                                     {"surprise": {"enabled": True}}))


def test_trainer_uses_weighted_loss_and_logs_plain_one(tmp_path):
    path = make_moving_h5(tmp_path / "d.h5")
    cfg = surprise_cfg(path, "frames", "trainer.max_steps=4", "loader.batch_size=8")
    tr = Trainer(cfg, data=build_data(cfg), run_dir=tmp_path / "run")
    batch = tr.to_device(next(iter(tr.data.train)))
    total, logs = compute_losses(tr.model, list(tr.terms), batch, cfg)
    assert "surprise/pred_loss_weighted" in logs and "pred_loss" in logs
    w = batch["clip_weight"]
    if not torch.all(w == w[0]):  # unequal weights -> weighted loss differs from the plain mean
        assert not torch.isclose(logs["surprise/pred_loss_weighted"], logs["pred_loss"])
    tr.fit()
    import pandas as pd
    df = pd.read_csv(tmp_path / "run" / "train.csv")
    assert {"pred_loss", "surprise/pred_loss_weighted", "surprise/batch_weight_mean"} <= set(df.columns)


def test_training_loss_is_the_weighted_one(tmp_path):
    """With no other terms, the loss we backprop must equal the weighted prediction loss."""
    path = make_moving_h5(tmp_path / "d.h5")
    cfg = surprise_cfg(path, "frames", "anti_collapse=none", "aux_loss=none", "loader.batch_size=16")
    tr = Trainer(cfg, data=build_data(cfg), run_dir=tmp_path / "run")
    batch = next(b for b in tr.data.train if not torch.all(b["clip_weight"] == b["clip_weight"][0]))
    total, logs = compute_losses(tr.model, list(tr.terms), tr.to_device(batch), cfg)
    torch.testing.assert_close(total.detach(), logs["surprise/pred_loss_weighted"])
    assert not torch.isclose(total.detach(), logs["pred_loss"])
