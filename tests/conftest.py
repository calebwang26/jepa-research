"""Shared helpers: a tiny config and fake data, so training tests run in seconds on CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from jepa_research.data import Data
from jepa_research.lewm import REPO_ROOT
from jepa_research.train import load_config

SMOKE = str(REPO_ROOT / "configs" / "smoke.yaml")
T, IMG, ACT = 4, 56, 2  # clip length, image size, raw action dim (packed: 5 * 2 = 10)


class FakeClips(Dataset):
    """Deterministic random clips shaped like LeWM's batches."""

    def __init__(self, n: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.pixels = torch.randn(n, T, 3, IMG, IMG, generator=g)
        self.action = torch.randn(n, T, 5 * ACT, generator=g)
        self.clip_indices = [(i // 4, i % 4) for i in range(n)]  # 4 clips per "episode"

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, i):
        return {"pixels": self.pixels[i], "action": self.action[i]}


def fake_data(n_train=24, n_val=8, batch_size=4, seed=0, shuffle=True) -> Data:
    train = DataLoader(
        FakeClips(n_train, seed), batch_size=batch_size, shuffle=shuffle, drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val = DataLoader(FakeClips(n_val, seed + 100), batch_size=batch_size)
    return Data(train, val, ACT, n_train // 4, n_val // 4)


@pytest.fixture
def smoke_cfg():
    def make(*overrides):
        return load_config([SMOKE, *overrides])

    return make


@pytest.fixture
def fake():
    return fake_data


def tworoom_available() -> bool:
    import os

    return os.path.exists(os.path.expanduser("~/.stable-wm/tworoom.h5"))


np.seterr(all="ignore")
