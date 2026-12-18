"""Shared helpers: a tiny config and fake data, so training tests run in seconds on CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from jepa_research.data import Data, train_loader
from jepa_research.lewm import REPO_ROOT
from jepa_research.train import load_config

SMOKE = str(REPO_ROOT / "configs" / "smoke.yaml")
T, IMG, ACT = 4, 56, 2  # clip length, image size, raw action dim (packed: 5 * 2 = 10)


class FakeClips(Dataset):
    """Deterministic random clips shaped like LeWM's batches."""

    def __init__(self, n: int, seed: int = 0, later: bool = False, t: int = T, body: bool = False):
        g = torch.Generator().manual_seed(seed)
        self.pixels = torch.randn(n, t, 3, IMG, IMG, generator=g)  # t: clip length (sleep: history + k)
        self.action = torch.randn(n, t, 5 * ACT, generator=g)
        self.clip_indices = [(i // 4, i % 4) for i in range(n)]  # 4 clips per "episode"
        self.later = later  # streams.prog: one later frame per clip; every 4th clip ends at its episode's end
        if later:
            self.pixels_later = torch.randn(n, 1, 3, IMG, IMG, generator=g)
            self.later_dt = torch.tensor([float(T - 1 + (0 if i % 4 == 3 else 1 + i % 7)) for i in range(n)])
        self.with_body = body  # I17: standardised proprio (t, 7) and gripper contact (t,) per frame
        if body:
            self.body = torch.randn(n, t, 7, generator=g)
            self.contact = (torch.rand(n, t, generator=g) > 0.7).float()

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, i):
        item = {"pixels": self.pixels[i], "action": self.action[i]}
        if self.later:
            item.update(pixels_later=self.pixels_later[i], later_dt=self.later_dt[i])
        if self.with_body:
            item.update(body=self.body[i], contact=self.contact[i])
        return item


def fake_data(n_train=24, n_val=8, batch_size=4, seed=0, shuffle=True, later=False, t=T, body=False) -> Data:
    train = train_loader(FakeClips(n_train, seed, later, t, body), seed, shuffle=shuffle, batch_size=batch_size)
    val = DataLoader(FakeClips(n_val, seed + 100, later, t, body), batch_size=batch_size)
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
