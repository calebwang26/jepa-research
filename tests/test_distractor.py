"""I13 phase 2: the distractor square (jepa_research.distractor) painted by the frame reader."""
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from conftest import SMOKE
from jepa_research.data import load_dataset, prepare_pixels
from jepa_research.distractor import Distractor, PlanningOverlay
from jepa_research.train import load_config
from test_frame_reader import cfg_for, make_h5

EPS = (37, 50, 23, 64)
HW = 56  # big enough for a 4 px square (0.0714 * 56)


@pytest.fixture
def h5(tmp_path):
    return make_h5(tmp_path / "d.h5", ep_lens=EPS, hw=HW)


def dataset(path, mode, *extra):
    cfg = cfg_for(path, "frames", img_size=HW)
    for kv in (f"data.distractor.mode={mode}", *extra):
        k, v = kv.split("=", 1)
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, k, OmegaConf.from_dotlist([f"x={v}"]).x)
    return load_dataset(cfg), cfg


def raw(path, rows):
    with h5py.File(path, "r") as f:
        return np.stack([f["pixels"][r] for r in rows])


def hwc(item, key="pixels"):
    return item[key].permute(0, 2, 3, 1).numpy()


def test_off_is_bit_identical_and_names(h5):
    ds, cfg = dataset(h5, "none")
    for i in (0, 5, len(ds) - 1):
        item = ds[i]
        assert np.array_equal(hwc(item), raw(h5, ds.frame_rows(i)))
        assert not any(k.startswith("distractor") for k in item)
    assert Distractor.from_cfg(cfg) is None
    base = load_config([SMOKE, "seed=1"]).run_name
    assert base.endswith("-sigreg-none-s1")
    for mode in ("fixed", "drift", "flicker"):
        assert load_config([SMOKE, "seed=1", f"data.distractor.mode={mode}"]).run_name == base.replace("-s1", f"-d{mode}-s1")
    assert load_config([SMOKE, "aux_loss=idm", "streams.slow.enabled=true", "streams.prog.enabled=true",
                        "data.distractor.mode=drift"]).run_name.endswith("-idm-slow-prog-ddrift-s0")


def test_bad_settings_refused(h5):
    with pytest.raises(ValueError, match="mode"):
        Distractor("blink", 0)
    with pytest.raises(ValueError, match="region"):
        Distractor("fixed", 0, size=0.3, region=(0, 0.8, 1, 1))
    with pytest.raises(ValueError, match="reader=frames"):
        cfg = cfg_for(h5, "swm", img_size=HW)
        cfg.data.distractor.mode = "fixed"
        load_dataset(cfg)


@pytest.mark.parametrize("mode", ["fixed", "drift", "flicker"])
def test_paints_only_the_square_and_reports_where(mode, h5):
    ds, cfg = dataset(h5, mode)
    d = Distractor.from_cfg(cfg)
    side = round(d.size * HW)
    for i in (0, 7, len(ds) - 1):
        item, rows = ds[i], ds.frame_rows(i)
        got, before = hwc(item), raw(h5, rows)
        xy, rgb = item["distractor_xy"].numpy(), item["distractor_rgb"].numpy()
        assert xy.shape == (len(rows), 2) and rgb.shape == (len(rows), 3)
        for t in range(len(rows)):
            changed = np.argwhere((got[t] != before[t]).any(-1))
            x0, y0 = int(round(xy[t, 0] * HW - side / 2)), int(round(xy[t, 1] * HW - side / 2))
            box = got[t, y0:y0 + side, x0:x0 + side]
            assert (box == np.round(rgb[t] * 255).astype(np.uint8)).all()
            assert ((changed >= [y0, x0]) & (changed < [y0 + side, x0 + side])).all()  # nothing outside the square
            assert y0 >= round(0.85 * HW) - 1  # inside the bottom band
        assert ((xy >= d.lo - 1e-6) & (xy <= d.hi + 1e-6)).all()


def test_deterministic_across_instances_access_order_and_workers(h5):
    a, _ = dataset(h5, "flicker")
    b, _ = dataset(h5, "flicker")
    order = [9, 3, 0, 9, 14]
    first = {i: a[i] for i in order}  # a has a history
    for i in order[::-1]:
        item = b[i]
        assert torch.equal(item["pixels"], first[i]["pixels"])
        assert torch.equal(item["distractor_xy"], first[i]["distractor_xy"])
    load = lambda w: next(iter(DataLoader(a, batch_size=8, num_workers=w)))  # noqa: E731
    one, two = load(0), load(2)
    assert torch.equal(one["pixels"], two["pixels"]) and torch.equal(one["distractor_rgb"], two["distractor_rgb"])


def test_fixed_is_constant_within_an_episode_and_differs_across(h5):
    ds, cfg = dataset(h5, "fixed")
    d = Distractor.from_cfg(cfg)
    per_ep = {}
    for ep, n in enumerate(EPS):
        xy, rgb = d.state(ep, np.arange(n))
        assert (xy == xy[0]).all() and (rgb == rgb[0]).all()
        per_ep[ep] = np.concatenate([xy[0], rgb[0]])
    assert len({tuple(np.round(v, 6)) for v in per_ep.values()}) == len(EPS)
    for i in range(len(ds)):  # the reader agrees
        ep = ds.clip_indices[i][0]
        assert np.allclose(ds[i]["distractor_xy"].numpy(), per_ep[ep][:2], atol=1e-6)


def test_drift_moves_by_a_bounded_step_and_bounces(h5):
    _, cfg = dataset(h5, "drift")
    d = Distractor.from_cfg(cfg)
    for ep in range(6):
        xy, rgb = d.state(ep, np.arange(400))
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        assert step.max() <= d.speed + 1e-9          # per recorded step
        assert step.min() > 0                         # always moving
        assert (rgb == rgb[0]).all()
        assert ((xy >= d.lo - 1e-9) & (xy <= d.hi + 1e-9)).all()
        assert np.isclose(xy[:, 1].min(), d.lo[1], atol=d.speed) and np.isclose(xy[:, 1].max(), d.hi[1], atol=d.speed)


def test_flicker_redraws_every_frame():
    d = Distractor("flicker", 3)
    xy, rgb = d.state(2, np.arange(50))
    assert (np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0).all() and (np.diff(rgb, axis=0) != 0).any(1).all()


def test_later_frame_and_sleep_clips_get_the_episodes_square(h5):
    ds, cfg = dataset(h5, "drift", "streams.prog.enabled=true", "streams.prog.max_ahead=4")
    d = Distractor.from_cfg(cfg)
    off = ds.base.offsets
    for i in range(len(ds)):
        ep, _ = ds.clip_indices[i]
        item = ds[i]
        later_row = ds.frame_rows(i)[-1] + ds.later_step(i) * ds.frameskip
        xy, _ = d.state(ep, [later_row - int(off[ep])])
        assert np.allclose(item["distractor_xy_later"].numpy(), xy, atol=1e-6)
        assert np.array_equal(hwc(item, "pixels_later"), d.apply(raw(h5, [later_row]), ep, [later_row - int(off[ep])])[0])
    # sleep: longer clips (history + k frames) paint the same square on the same recorded frame
    short, _ = dataset(h5, "drift")
    long, _ = dataset(h5, "drift", "num_preds=3")
    seen = {}
    for clips in (short, long):
        for i in range(len(clips)):
            px = hwc(clips[i])
            for t, r in enumerate(clips.frame_rows(i)):
                if r in seen:
                    assert np.array_equal(seen[r], px[t]), r
                seen[r] = px[t]


def test_eval_encoder_paints_the_same_frames(h5):
    from jepa_research.evaluation import encode_frames_h5

    ds, cfg = dataset(h5, "drift")
    d = Distractor.from_cfg(cfg)

    class Spy(torch.nn.Module):
        seen = []

        def encode(self, info):
            self.seen.append(info["pixels"][:, 0])
            return {"emb": info["pixels"].flatten(2).mean(-1, keepdim=True)}

    spy = Spy()
    out = encode_frames_h5(spy, h5, [1, 3], stride=3, img_size=HW, device="cpu", columns=("proprio",), distractor=d)
    seen = torch.cat(spy.seen)
    rows = np.concatenate([ds.base.offsets[e] + np.arange(0, EPS[e], 3) for e in (1, 3)])
    eps = np.concatenate([np.full(len(np.arange(0, EPS[e], 3)), e) for e in (1, 3)])
    for j in (0, 5, len(rows) - 1):
        ep, row = int(eps[j]), int(rows[j])
        painted, xy, rgb = d.apply(raw(h5, [row]), ep, [row - int(ds.base.offsets[ep])])
        want = prepare_pixels(torch.from_numpy(painted).permute(0, 3, 1, 2), HW)[0]
        torch.testing.assert_close(seen[j], want, rtol=0, atol=0)
        assert np.allclose(out["distractor_xy"][j], xy[0]) and np.allclose(out["distractor_rgb"][j], rgb[0])
    plain = encode_frames_h5(Spy(), h5, [1], stride=3, img_size=HW, device="cpu", columns=("proprio",))
    assert "distractor_xy" not in plain
    # small batches that split episodes: the truth still lines up frame by frame
    small = encode_frames_h5(Spy(), h5, [0, 1, 3], stride=2, img_size=HW, device="cpu", columns=("proprio",),
                             distractor=d, batch=5)
    for j, (ep, row) in enumerate(zip(small["episode"], np.concatenate([ds.base.offsets[e] + np.arange(0, EPS[e], 2)
                                                                       for e in (0, 1, 3)]))):
        xy, _ = d.state(int(ep), [int(row - ds.base.offsets[ep])])
        assert np.allclose(small["distractor_xy"][j], xy[0])
    with pytest.raises(ValueError, match="increasing rows"):
        encode_frames_h5(Spy(), h5, [3, 1], stride=3, img_size=HW, device="cpu", columns=("proprio",), distractor=d)


def test_planning_overlay_draws_independently():
    d = Distractor("fixed", 0)
    po = PlanningOverlay(d, lambda a: a)
    img = np.zeros((224, 224, 3), np.uint8)
    a, b = po(img), po(img)
    assert a.shape == img.shape and (a != 0).any() and not np.array_equal(a, b)
    assert (img == 0).all()  # the input is not painted in place
    # the form stable-worldmodel's policy passes: one channel-first uint8 image per call
    from torchvision import tv_tensors
    seen = []
    po = PlanningOverlay(d, lambda x: seen.append(x) or x, seed=1)
    out = po(tv_tensors.Image(torch.zeros(3, 224, 224, dtype=torch.uint8)))
    assert isinstance(seen[0], tv_tensors.Image) and out.shape == (3, 224, 224) and out.dtype == torch.uint8
    side = round(d.size * 224)
    assert (out != 0).any(0).sum() == side * side  # one square, channel-first, nothing else
