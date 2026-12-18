"""I07 "look where you act": the foveal second view (jepa_research.fovea)."""
from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from conftest import ACT, IMG, SMOKE, FakeClips
from jepa_research.data import Data, load_dataset, train_loader
from jepa_research.fovea import (Fovea, FoveaJEPA, PlanningFovea, camera_matrix, clamp_center, cls_features,
                                 effector_from_info, foveate, project)
from jepa_research.lewm import REPO_ROOT, build_model, model_config
from jepa_research.train import Trainer, load_config
from test_frame_reader import cfg_for, make_h5

CUBE = str(REPO_ROOT / "configs" / "cube.yaml")
FRONT = dict(pos=(1.053, -0.014, 0.639), xyaxes=(0, 1, 0, -0.628, 0.001, 0.778), fovy_deg=45, width=224, height=224)
# tiny fovea for CPU tests: 16 px crop of the 56 px smoke frames, kept at 56 px
TINY = ["data.fovea.enabled=true", "data.fovea.frame_px=56", "data.fovea.crop_px=16", "data.fovea.out_px=56"]


def tiny_P(frame=56):
    """A camera 1 m above the origin looking straight down: world (x, y) -> pixels."""
    return camera_matrix(pos=(0, 0, 1), xyaxes=(1, 0, 0, 0, 1, 0), fovy_deg=60, width=frame, height=frame)


def with_P(*overrides):
    cfg = load_config([SMOKE, *TINY, *overrides])
    cfg.data.fovea.P = tiny_P().tolist()
    return cfg


# ----------------------------------------------------------------------------- camera maths


def test_configured_cube_camera_is_the_simulators_front_pixels_camera():
    P = np.array(OmegaConf.load(CUBE).data.fovea.P, float)
    np.testing.assert_allclose(P, camera_matrix(**FRONT), rtol=1e-9, atol=1e-8)
    # the table centre in front of the robot lands mid-image, a bit below the centre row
    u, v = project(P, [0.425, 0.0, 0.02])
    assert 100 < u < 124 and 112 < v < 150


def test_projection_geometry_on_a_synthetic_camera():
    P = tiny_P(100)
    np.testing.assert_allclose(project(P, [0, 0, 0]), [50, 50], atol=1e-9)    # optical axis -> image centre
    u, v = project(P, [0.1, 0, 0])
    assert u > 50 and abs(v - 50) < 1e-9                                      # camera x = image right
    u, v = project(P, [0, 0.1, 0])
    assert v < 50 and abs(u - 50) < 1e-9                                      # camera y = image UP (v down)
    f = 50 / np.tan(np.radians(30))
    np.testing.assert_allclose(project(P, [0.2, 0, 0.5]), [50 + f * 0.2 / 0.5, 50], atol=1e-9)  # pinhole: f x / depth
    pts = np.random.default_rng(0).normal(size=(4, 5, 3)) * 0.1
    assert project(P, pts).shape == (4, 5, 2)


def test_dlt_fit_recovers_a_camera_and_red_centroids():
    from fit_camera import fit_dlt, red_centroids

    P = camera_matrix(**FRONT)
    xyz = np.random.default_rng(1).uniform([0.25, -0.3, 0.0], [0.6, 0.3, 0.3], size=(200, 3))
    np.testing.assert_allclose(fit_dlt(xyz, project(P, xyz)), P, rtol=1e-6, atol=1e-6)
    frames = np.zeros((2, 32, 32, 3), np.uint8)
    frames[0, 10:14, 20:26] = (200, 10, 10)   # 24 red px, centre (23, 12)
    frames[1, 0, 0] = (200, 10, 10)            # too few
    uv, ok = red_centroids(frames)
    assert ok.tolist() == [True, False]
    np.testing.assert_allclose(uv[0], [23.0, 12.0])


def test_crop_centre_is_clamped_so_the_crop_stays_inside_the_frame():
    f = Fovea(tiny_P(), frame_px=56, crop_px=16)
    far = np.array([[5.0, 5.0, 0.0], [-5.0, -5.0, 0.0], [0.0, 0.0, 0.0]])  # way off-frame, and the centre
    xy = f.xy(far)
    h = 16 / 56 / 2
    assert ((xy >= h - 1e-6) & (xy <= 1 - h + 1e-6)).all()
    np.testing.assert_allclose(xy[2], [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(clamp_center(torch.tensor([[0.0, 1.0]]), 0.5), [[0.25, 0.75]])


def test_foveate_cuts_exactly_the_window_and_never_pads():
    img = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    # crop 8 px out of 32, kept at 8 px: bilinear samples land on pixel centres -> an exact slice
    xy = torch.tensor([[(4 + 4) / 32, (10 + 4) / 32], [0.0, 1.0]])  # second: pushed in from the corner
    out = foveate(img, xy, 8 / 32, 8)
    torch.testing.assert_close(out[0], img[0, :, 10:18, 4:12])
    torch.testing.assert_close(out[1], img[1, :, 24:32, 0:8])
    assert foveate(img, xy, 8 / 32, 24).shape == (2, 3, 24, 24)


# ----------------------------------------------------------------------------- off = identical


def test_off_by_default_identical_model_and_names(smoke_cfg):
    cfg = smoke_cfg()
    assert not cfg.data.fovea.enabled and "fovea" not in cfg.run_name
    mc = model_config(cfg, ACT)
    assert mc._target_ == "jepa.JEPA" and mc.projector.input_dim == cfg.embed_dim and "crop_px" not in mc
    assert Fovea.from_cfg(cfg) is None
    assert with_P("aux_loss=idm").run_name.endswith("-sigreg-idm-fovea-s0")
    assert load_config([CUBE, "aux_loss=idm", "data.fovea.enabled=true"]).run_name == "cube-sigreg-idm-fovea-s0"
    m = build_model(mc)
    px = torch.randn(3, 3, IMG, IMG)
    torch.testing.assert_close(cls_features(m.eval(), px),
                               m.encoder(px, interpolate_pos_encoding=True).last_hidden_state[:, 0])


def test_reader_without_fovea_adds_nothing(tmp_path):
    path = make_h5(tmp_path / "d.h5", hw=32)
    ds = load_dataset(cfg_for(path, "frames"))
    assert not any(k.startswith("fovea") for k in ds[0]) and ds.fovea is None


# ----------------------------------------------------------------------------- the model


def fovea_model(cfg=None):
    cfg = cfg or with_P()
    torch.manual_seed(0)
    return build_model(model_config(cfg, ACT)).eval()


def test_note_shape_unchanged_and_both_views_count():
    m = fovea_model()
    assert isinstance(m, FoveaJEPA) and m.projector.net[0].in_features == 2 * 192
    px, xy = torch.randn(2, 4, 3, IMG, IMG), torch.rand(2, 4, 2)
    z = m.encode({"pixels": px, "fovea_xy": xy})["emb"]
    assert z.shape == (2, 4, 192)
    # moving only the fovea changes the note; the note equals projector([CLS_full, CLS_fovea])
    z2 = m.encode({"pixels": px, "fovea_xy": 1 - xy})["emb"]
    assert not torch.allclose(z, z2)
    flat, fxy = px.flatten(0, 1), xy.flatten(0, 1)
    fov = foveate(flat, fxy, 16 / 56, 56)
    cls = lambda x: m.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]  # noqa: E731
    torch.testing.assert_close(z.flatten(0, 1), m.projector(torch.cat([cls(flat), cls(fov)], -1)), rtol=1e-4, atol=1e-5)
    with pytest.raises(KeyError, match="fovea_xy"):
        m.encode({"pixels": px})
    with pytest.raises(ValueError, match="fovea_xy must be"):
        m.encode({"pixels": px, "fovea_xy": xy[:, :2]})


def test_smaller_fovea_input_uses_a_second_pass():
    m = fovea_model(with_P("data.fovea.out_px=28"))
    assert m.encode({"pixels": torch.randn(2, 1, 3, IMG, IMG), "fovea_xy": torch.rand(2, 1, 2)})["emb"].shape == (2, 1, 192)


# ----------------------------------------------------------------------------- data, eval, planning


def h5_with_hand(tmp_path, hw=56):
    path = make_h5(tmp_path / "d.h5", hw=hw)
    with h5py.File(path, "a") as f:
        n = len(f["action"])
        f.create_dataset("proprio_effector_pos", data=np.random.default_rng(3).uniform(-0.4, 0.4, size=(n, 3)))
    return path


def fovea_cfg(path, *extra):
    cfg = cfg_for(path, "frames", img_size=56)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([*TINY, *extra]))
    cfg.data.fovea.P = tiny_P().tolist()
    return cfg


def test_reader_gives_each_frame_its_hand_centre_and_the_later_frame_too(tmp_path):
    path = h5_with_hand(tmp_path)
    with h5py.File(path) as f:
        hand = f["proprio_effector_pos"][:]
    ds = load_dataset(fovea_cfg(path, "streams.prog.enabled=true", "streams.prog.max_ahead=3"))
    f = Fovea.from_cfg(fovea_cfg(path))
    for i in (0, 9, len(ds) - 1):
        item, rows = ds[i], ds.frame_rows(i)
        assert item["fovea_xy"].shape == (len(rows), 2) and item["fovea_xy"].dtype == torch.float32
        np.testing.assert_allclose(item["fovea_xy"].numpy(), f.xy(hand[rows]), atol=1e-6)
        later = rows[-1] + ds.later_step(i) * ds.frameskip
        np.testing.assert_allclose(item["fovea_xy_later"].numpy(), f.xy(hand[[later]]), atol=1e-6)
    import pickle
    assert pickle.loads(pickle.dumps(ds))._hand is None  # workers re-read the column, it is not piped over
    with pytest.raises(ValueError, match="reader=frames"):
        load_dataset(OmegaConf.merge(fovea_cfg(path), OmegaConf.from_dotlist(["data.reader=swm"])))


def test_eval_encoder_and_drift_clips_get_the_same_centres_as_training(tmp_path):
    from jepa_research.evaluation import encode_frames_h5, fovea_coverage, imagine_batches

    path = h5_with_hand(tmp_path)
    cfg = fovea_cfg(path)
    f, ds = Fovea.from_cfg(cfg), load_dataset(cfg)

    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []

        def encode(self, info):
            self.seen.append(info["fovea_xy"].clone())
            b, t = info["pixels"].shape[:2]
            info["emb"] = torch.zeros(b, t, 4)
            info["act_emb"] = torch.zeros(b, t, 4)
            return info

        def predict(self, emb, act):
            return emb

    spy = Spy()
    out = encode_frames_h5(spy, path, [1, 3], stride=3, img_size=56, device="cpu", batch=7,
                           columns=("proprio_effector_pos",), fovea=f)
    seen = torch.cat(spy.seen)[:, 0].numpy()
    np.testing.assert_allclose(seen, f.xy(out["proprio_effector_pos"]), atol=1e-6)
    np.testing.assert_allclose(out["fovea_xy"], seen)
    cov = fovea_coverage(f, {"fovea_xy": out["fovea_xy"], "privileged_block_0_pos": out["proprio_effector_pos"]})
    assert cov["fovea/cube_in_crop_frac"] == 1.0  # a point the crop is centred on is inside it (unless clamped far)
    spy = Spy()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, [0, 5]), batch_size=2)
    list(imagine_batches(spy, loader, 3, 1, 56, "cpu"))
    torch.testing.assert_close(spy.seen[0], torch.stack([ds[0]["fovea_xy"], ds[5]["fovea_xy"]]))


def test_planning_fovea_uses_live_hand_and_goal_recorded_hand():
    f = Fovea(tiny_P(), frame_px=56, crop_px=16)
    rng = np.random.default_rng(0)
    live, goal_hand = rng.uniform(-0.3, 0.3, (2, 3, 3)), rng.uniform(-0.3, 0.3, (2, 3, 3))
    info = {"pixels": np.zeros((2, 3, 56, 56, 3), np.uint8), "goal": np.zeros((2, 3, 56, 56, 3), np.uint8),
            "proprio/effector_pos": live, "goal_proprio_effector_pos": goal_hand, "other": 1}
    out = PlanningFovea(f)(info)
    np.testing.assert_allclose(out["fovea_xy"], f.xy(live))
    np.testing.assert_allclose(out["goal_fovea_xy"], f.xy(goal_hand))
    assert out["fovea_xy"].shape == (2, 3, 2) and "fovea_xy" not in info and out["other"] == 1
    # fallback: OGBench's state observation stores (hand - centre) * 10 in dims 12:15
    obs = np.zeros((2, 3, 28))
    obs[..., 12:15] = (live - [0.425, 0, 0]) * 10
    np.testing.assert_allclose(effector_from_info({"observation": obs}), live)
    with pytest.raises(KeyError, match="hand position"):
        effector_from_info({"pixels": 0}, "goal_")


def test_lewm_get_cost_foveates_the_goal_at_the_goal_hand():
    """LeWM's own planner entry point (third_party/le-wm/jepa.py get_cost): the goal image must be
    encoded with goal_fovea_xy and the observation with fovea_xy."""
    m = fovea_model()
    seen = []
    orig = m.cls_features
    m.cls_features = lambda px, xy: seen.append(xy.clone()) or orig(px, xy)
    B, S, H, horizon = 1, 3, 1, 4  # LeWM's criterion broadcasts the goal over (S, T): B = 1 here
    xy, gxy = torch.full((B, S, H, 2), 0.3), torch.full((B, S, H, 2), 0.7)
    info = {"pixels": torch.randn(B, S, H, 3, IMG, IMG), "goal": torch.randn(B, S, H, 3, IMG, IMG),
            "action": torch.zeros(B, S, H, 5 * ACT), "fovea_xy": xy, "goal_fovea_xy": gxy}
    with torch.no_grad():
        cost = m.get_cost(info, torch.randn(B, S, horizon, 5 * ACT))
    assert cost.shape == (B, S)
    torch.testing.assert_close(seen[0], torch.full((B * H, 2), 0.7))  # goal first
    torch.testing.assert_close(seen[1], torch.full((B * H, 2), 0.3))  # then the observation


# ----------------------------------------------------------------------------- training


class FoveaClips(FakeClips):
    def __init__(self, n, seed=0, later=False, t=4):
        super().__init__(n, seed, later, t)
        g = torch.Generator().manual_seed(seed + 7)
        self.xy = torch.rand(n, t, 2, generator=g)
        self.xy_later = torch.rand(n, 1, 2, generator=g)

    def __getitem__(self, i):
        item = super().__getitem__(i)
        item["fovea_xy"] = self.xy[i]
        if self.later:
            item["fovea_xy_later"] = self.xy_later[i]
        return item


def fovea_data(later=False, t=4):
    train = train_loader(FoveaClips(24, 0, later, t), 0, batch_size=4)
    val = torch.utils.data.DataLoader(FoveaClips(8, 100, later, t), batch_size=4)
    return Data(train, val, ACT, 6, 2)


@pytest.mark.parametrize("extra,later,t", [
    (["aux_loss=idm"], False, 4),                                          # the first launch's arm
    (["streams.prog.enabled=true", "streams.slow.enabled=true"], True, 4),  # later frame gets its own centre
    (["rollout.k=3"], False, 6),                                           # dreaming while awake (PR #51)
    (["sur.enabled=true", "sur.g_max=1.2", "num_preds=1"], False, 4),
])
def test_tiny_cpu_training_and_reload(extra, later, t, tmp_path):
    from jepa_research.evaluation import load_model

    cfg = with_P(*extra)
    tr = Trainer(cfg, data=fovea_data(later, t), run_dir=tmp_path)
    enc = next(tr.model.encoder.parameters()).detach().clone()
    summary = tr.fit()
    assert summary["steps"] == 3 and np.isfinite(summary["loss"]) and "cls_eff_rank" in summary
    assert not torch.equal(enc, next(tr.model.encoder.parameters()))
    saved = json.loads((tmp_path / "checkpoints" / "config.json").read_text())
    assert saved["_target_"] == "jepa_research.fovea.FoveaJEPA" and saved["projector"]["input_dim"] == 384
    m, _ = load_model(tmp_path / "checkpoints" / "weights_epoch_1.pt")
    assert isinstance(m, FoveaJEPA)
    b = next(iter(tr.data.val))
    z = m.encode({"pixels": b["pixels"], "fovea_xy": b["fovea_xy"]})["emb"]
    tr.model.eval()
    torch.testing.assert_close(z, tr.model.encode({"pixels": b["pixels"], "fovea_xy": b["fovea_xy"]})["emb"])


@pytest.mark.parametrize("bad,match", [
    ("anti_collapse=ema_target", "ema_target"),
    ("evo.enabled=true", "evo"),
    ("data.reader=swm", "reader=frames"),
])
def test_refuses_what_it_does_not_support(bad, match):
    with pytest.raises(ValueError, match=match):
        Trainer(with_P(bad, "aux_loss=idm"), data=fovea_data())
    with pytest.raises(ValueError, match="data.fovea.P"):
        Trainer(load_config([SMOKE, *TINY]), data=fovea_data())
