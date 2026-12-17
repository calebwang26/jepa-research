"""data.reader=frames must give exactly what LeWM's swm reader gives.

Raw pixels (uint8) and every non-pixel column must be bit-identical item by
item; GPU-side prepare_pixels() must match LeWM's CPU image transform."""
import importlib.util

import h5py
import hdf5plugin
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research.data import FrameClips, build_data, load_dataset, prepare_pixels
from jepa_research.lewm import REPO_ROOT
from jepa_research.train import load_config

from conftest import tworoom_available

SMOKE = str(REPO_ROOT / "configs" / "smoke.yaml")


def make_h5(path, ep_lens=(37, 50, 23, 64), hw=32, chunk=100, seed=0):
    """A small file in stable-worldmodel's HDF5 layout."""
    rng = np.random.default_rng(seed)
    n = sum(ep_lens)
    act = rng.normal(size=(n, 2)).astype(np.float32)
    off = np.cumsum([0, *ep_lens[:-1]])
    act[off + np.array(ep_lens) - 1] = np.nan  # swm marks episode ends with NaN actions
    with h5py.File(path, "w") as f:
        f.create_dataset("pixels", data=rng.integers(0, 256, (n, hw, hw, 3), dtype=np.uint8),
                         chunks=(min(chunk, n), hw, hw, 3), **hdf5plugin.Blosc(cname="lz4", clevel=5))
        f.create_dataset("action", data=act)
        f.create_dataset("proprio", data=rng.normal(size=(n, 3)))
        f.create_dataset("ep_len", data=np.array(ep_lens, dtype=np.int32))
        f.create_dataset("ep_offset", data=off.astype(np.int64))
    return path


def cfg_for(path, reader, img_size=32, frameskip=3):
    return load_config([
        SMOKE,
        f"data.dataset.name={path}",
        f"data.dataset.frameskip={frameskip}",
        "data.dataset.keys_to_load=[pixels,action,proprio]",
        "data.dataset.keys_to_cache=[action]",
        f"data.reader={reader}",
        f"img_size={img_size}",
    ])


def equal(a, b):
    return torch.equal(a, b) if not a.is_floating_point() else torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)


def assert_same_items(path, idxs=None, img_size=32, frameskip=3, pix_atol=1e-5):
    fast = load_dataset(cfg_for(path, "frames", img_size, frameskip))
    slow = load_dataset(cfg_for(path, "swm", img_size, frameskip))
    assert isinstance(fast, FrameClips)
    assert fast.clip_indices == slow.clip_indices
    raw_tf, slow_tf = slow.transform, slow.transform
    idxs = range(len(fast)) if idxs is None else idxs
    for i in idxs:
        a = fast[i]
        slow.transform = None
        raw = slow[i]
        slow.transform = slow_tf
        b = slow[i]
        assert set(a) == set(b)
        # raw pixels: bit-identical uint8
        assert a["pixels"].dtype == torch.uint8 and torch.equal(a["pixels"], raw["pixels"]), i
        # LeWM's CPU image transform == ours (on whatever device)
        assert torch.allclose(prepare_pixels(a["pixels"], img_size), b["pixels"], atol=pix_atol, rtol=0), i
        for k in a:
            if k != "pixels":
                assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype, k
                assert equal(a[k], b[k]), (i, k)
    return fast, slow


def test_items_match_swm(tmp_path):
    assert_same_items(make_h5(tmp_path / "d.h5"))


def test_items_match_swm_with_resize(tmp_path):
    assert_same_items(make_h5(tmp_path / "d.h5"), img_size=16)


def test_items_match_swm_after_rechunk(tmp_path):
    spec = importlib.util.spec_from_file_location("rechunk_h5", REPO_ROOT / "scripts" / "rechunk_h5.py")
    rechunk_h5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rechunk_h5)
    src = make_h5(tmp_path / "src.h5")
    dst = tmp_path / "one.h5"
    rechunk_h5.rechunk(str(src), str(dst), block=40, log=lambda *_: None)
    fast = load_dataset(cfg_for(dst, "frames"))
    slow = load_dataset(cfg_for(src, "swm"))
    for i in range(len(fast)):
        a, b = fast[i], slow[i]
        assert torch.allclose(prepare_pixels(a["pixels"], 32), b["pixels"], atol=1e-5, rtol=0)
        assert equal(a["action"], b["action"]) and equal(a["proprio"], b["proprio"])


def test_loader_batches_match_swm(tmp_path):
    """Through DataLoader workers (pickling) and the train split, batch for batch."""
    path = make_h5(tmp_path / "d.h5", ep_lens=(30, 41, 25, 33, 30, 28, 35, 30, 26, 40))  # >= 1 val episode
    batches = {}
    for reader in ["frames", "swm"]:
        cfg = OmegaConf.merge(cfg_for(path, reader), {"loader": {"num_workers": 2, "batch_size": 8,
                                                                  "persistent_workers": False}})
        d = build_data(cfg)
        batches[reader] = [next(iter(d.train)), next(iter(d.val))]
    for a, b in zip(*batches.values()):
        assert torch.allclose(prepare_pixels(a["pixels"], 32), b["pixels"], atol=1e-5, rtol=0)
        assert equal(a["action"], b["action"]) and equal(a["proprio"], b["proprio"])


def test_prepare_pixels_passes_floats_through():
    x = torch.randn(2, 4, 3, 8, 8)
    assert prepare_pixels(x, 8) is x


def test_bad_reader_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_dataset(cfg_for(make_h5(tmp_path / "d.h5"), "nope"))


@pytest.mark.skipif(not tworoom_available(), reason="tworoom.h5 not present")
def test_items_match_swm_on_real_tworoom():
    import os
    path = os.path.expanduser("~/.stable-wm/tworoom.h5")
    rng = np.random.default_rng(0)
    cfg = load_config([SMOKE])  # tworoom keys, frameskip, img_size 56 (resize path)
    fast = load_dataset(OmegaConf.merge(cfg, {"data": {"reader": "frames"}}))
    slow = load_dataset(OmegaConf.merge(cfg, {"data": {"reader": "swm"}}))
    for i in rng.integers(0, len(fast), size=40).tolist():
        a, b = fast[i], slow[i]
        assert torch.allclose(prepare_pixels(a["pixels"], cfg.img_size), b["pixels"], atol=1e-5, rtol=0), i
        for k in a:
            if k != "pixels":
                assert equal(a[k], b[k]), (i, k)
