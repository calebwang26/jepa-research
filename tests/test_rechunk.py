"""scripts/rechunk_h5.py: same data, one-frame pixel chunks."""
import importlib.util
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "rechunk_h5", Path(__file__).resolve().parents[1] / "scripts" / "rechunk_h5.py"
)
rechunk_h5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rechunk_h5)


def make_src(path, n=230):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.attrs["env"] = "fake"
        px = f.create_dataset("pixels", data=rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8),
                              chunks=(100, 8, 8, 3), **hdf5plugin.Blosc(cname="lz4", clevel=5))
        px.attrs["note"] = "frames"
        act = rng.normal(size=(n, 5)).astype(np.float32)
        act[[99, 229]] = np.nan  # episode ends are NaN in real files
        f.create_dataset("action", data=act, chunks=(50, 5))
        f.create_dataset("ep_len", data=np.array([100, 130], dtype=np.int32))
        f.create_dataset("task", data=np.array([b"a"] * n, dtype=object), dtype=h5py.string_dtype())


def test_rechunk_keeps_data_and_sets_one_frame_chunks(tmp_path):
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    make_src(src)
    rechunk_h5.main([str(src), str(dst), "--block", "64", "--check", "50"])
    with h5py.File(src, "r") as a, h5py.File(dst, "r") as b:
        assert b["pixels"].chunks == (1, 8, 8, 3)
        assert str(rechunk_h5.BLOSC_ID) in b["pixels"]._filters or rechunk_h5.BLOSC_ID in b["pixels"]._filters
        assert np.array_equal(a["pixels"][:], b["pixels"][:])  # every frame, not just a sample
        assert b["action"].chunks == a["action"].chunks
        assert b.attrs["env"] == "fake" and b["pixels"].attrs["note"] == "frames"
    assert not (tmp_path / "dst.h5.tmp").exists()


def test_check_catches_a_changed_frame(tmp_path):
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    make_src(src)
    rechunk_h5.rechunk(str(src), str(dst), block=64, log=lambda *_: None)
    with h5py.File(dst, "a") as b:
        b["pixels"][:] = 0
    with pytest.raises(AssertionError):
        rechunk_h5.check(str(src), str(dst), n=20)


def test_check_catches_a_changed_action_value(tmp_path):
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    make_src(src)
    rechunk_h5.rechunk(str(src), str(dst), block=64, log=lambda *_: None)
    with h5py.File(dst, "a") as b:
        b["action"][5, 0] += 1
    with pytest.raises(AssertionError, match="action"):
        rechunk_h5.check(str(src), str(dst), n=5)
