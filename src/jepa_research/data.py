"""Training data: LeWM's dataset + preprocessing, split by whole episodes.

What one training example is: a clip of `history_size + num_preds` frames
(default 3 + 1 = 4) taken `frameskip` env steps apart, plus the packed action
chunk between each pair of frames. Clips are cut starting at EVERY env step, so
neighbouring clips overlap almost completely.

Why split by episode (LeWM splits clips at random): if clip "episode 7,
start 11" is in validation while "episode 7, start 10" is in training, the
validation clip is a near-copy of a training clip and the validation loss looks
better than it is. Here every validation clip comes from an episode the model
never trained on.

Two seeds, on purpose:
  data_seed  which episodes are train vs val. The SAME for every run, so all
             methods are compared on the same data.
  seed       batch order (and model init, set in train.py). Varies per run.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset

from .lewm import ensure_importable


@dataclass
class Data:
    train: DataLoader
    val: DataLoader
    action_dim: int          # size of one raw env action
    n_train_episodes: int
    n_val_episodes: int


def _resolve_name(name: str) -> str:
    """Absolute/~ paths are used as given; anything else is resolved by
    stable-worldmodel under $STABLEWM_HOME/datasets (as in LeWM)."""
    return os.path.expanduser(name) if name.startswith(("~", "/")) else name


def load_dataset(cfg: DictConfig):
    """LeWM's dataset with LeWM's transforms (same code as third_party/le-wm/train.py):
    ImageNet-normalize + resize the pixels, z-score every other loaded column."""
    ensure_importable()
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from utils import get_column_normalizer, get_img_preprocessor

    ds_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    name = _resolve_name(ds_cfg.pop("name"))
    ds_cfg["num_steps"] = cfg.history_size + cfg.num_preds
    dataset = swm.data.load_dataset(name, transform=None, **ds_cfg)

    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]
    for col in cfg.data.dataset.keys_to_load:
        if not col.startswith("pixels"):
            transforms.append(get_column_normalizer(dataset, col, col))
    dataset.transform = spt.data.transforms.Compose(*transforms)
    return dataset


def episode_split(clip_episode: np.ndarray, train_frac: float, data_seed: int):
    """Indices of train and val clips, with whole episodes on one side only."""
    episodes = np.unique(clip_episode)
    rng = np.random.default_rng(data_seed)
    shuffled = rng.permutation(episodes)
    n_train = int(round(train_frac * len(episodes)))
    train_eps = shuffled[:n_train]
    is_train = np.isin(clip_episode, train_eps)
    return np.flatnonzero(is_train), np.flatnonzero(~is_train), n_train, len(episodes) - n_train


def _seed_worker(worker_id: int) -> None:
    """Each dataloader worker gets its own, reproducible numpy/random seed
    (torch already derives one per worker from the loader's generator)."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def build_data(cfg: DictConfig, dataset=None) -> Data:
    dataset = dataset if dataset is not None else load_dataset(cfg)
    clip_episode = np.asarray(dataset.clip_indices)[:, 0]
    train_idx, val_idx, n_tr, n_va = episode_split(
        clip_episode, cfg.data.train_split, cfg.data_seed
    )

    # A fixed subset of validation clips (chosen by data_seed), so validation is
    # cheap and every run is scored on exactly the same clips.
    n_val = cfg.data.get("val_clips")
    if n_val and n_val < len(val_idx):
        rng = np.random.default_rng(cfg.data_seed + 1)
        val_idx = np.sort(rng.choice(val_idx, size=n_val, replace=False))

    loader_kw = OmegaConf.to_container(cfg.loader, resolve=True)
    if loader_kw.get("num_workers", 0) == 0:
        loader_kw.pop("persistent_workers", None)
        loader_kw.pop("prefetch_factor", None)

    train = DataLoader(
        Subset(dataset, train_idx.tolist()),
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(cfg.seed),
        worker_init_fn=_seed_worker,
        **loader_kw,
    )
    val = DataLoader(
        Subset(dataset, val_idx.tolist()),
        shuffle=False,
        drop_last=False,
        worker_init_fn=_seed_worker,
        **loader_kw,
    )
    return Data(train, val, dataset.get_dim("action"), n_tr, n_va)
