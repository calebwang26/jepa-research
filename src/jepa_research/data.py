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
from torch.utils.data import DataLoader, Sampler, Subset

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
    ImageNet-normalize + resize the pixels, z-score every other loaded column.

    data.reader = "frames" (default) wraps it in FrameClips: same clips, but only
    the frames a clip uses are read, and pixels stay uint8 for prepare_pixels()
    to normalize on the GPU. data.reader = "swm" is LeWM's path, unchanged."""
    ensure_importable()
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from utils import get_column_normalizer, get_img_preprocessor

    ds_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    name = _resolve_name(ds_cfg.pop("name"))
    ds_cfg["num_steps"] = cfg.history_size + cfg.num_preds
    dataset = swm.data.load_dataset(name, transform=None, **ds_cfg)

    normalizers = [
        get_column_normalizer(dataset, col, col)
        for col in cfg.data.dataset.keys_to_load
        if not col.startswith("pixels")
    ]
    reader = cfg.data.get("reader", "frames")
    prog = cfg.get("streams") and cfg.streams.get("prog") and cfg.streams.prog.enabled
    if prog and reader != "frames":
        raise ValueError("streams.prog needs data.reader=frames (it reads one extra later frame per clip)")
    from .distractor import Distractor

    distractor = Distractor.from_cfg(cfg)
    if distractor is not None and reader != "frames":
        raise ValueError("data.distractor needs data.reader=frames (it paints the raw uint8 frames)")
    from .fovea import Fovea

    fovea = Fovea.from_cfg(cfg)
    if fovea is not None and reader != "frames":
        raise ValueError("data.fovea needs data.reader=frames (it adds each frame's hand position, fovea_xy)")
    if reader == "frames":
        dataset = FrameClips(dataset, spt.data.transforms.Compose(*normalizers) if normalizers else None,
                             later_max=int(cfg.streams.prog.max_ahead) if prog else 0, later_seed=cfg.data_seed,
                             distractor=distractor, fovea=fovea)
    elif reader == "swm":
        img = get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)
        dataset.transform = spt.data.transforms.Compose(img, *normalizers)
    else:
        raise ValueError(f"data.reader must be 'frames' or 'swm', got {reader!r}")
    if cfg.get("surprise") and cfg.surprise.get("enabled"):
        from .surprise import add_surprise_weights

        dataset = add_surprise_weights(dataset, cfg)
    from .body import add_body_targets, needs_body

    if needs_body(cfg):  # I17: the robot's own proprioception per frame (body, contact); off = untouched
        dataset = add_body_targets(dataset)
    return dataset


class FrameClips(torch.utils.data.Dataset):
    """The same clips as stable-worldmodel's HDF5Dataset, read faster.

    swm reads all `num_steps * frameskip` frames of a clip (20 on Cube) and then
    keeps every frameskip-th one (4). Pixels are compressed in chunks, so that
    means decompressing every chunk the 20 frames touch. Here each kept frame is
    read on its own: with one-frame chunks (scripts/rechunk_h5.py) a clip
    decompresses exactly 4 frames. Every non-pixel column goes through swm's
    own code path, so it is identical by construction; tests/test_frame_reader.py
    checks every column against swm item by item.

    Pixels come out as uint8 (T, C, H, W): 4x less to copy between processes;
    prepare_pixels() does LeWM's float/normalize/resize on the GPU.
    """

    def __init__(self, base, transform=None, later_max: int = 0, later_seed: int = 0, distractor=None, fovea=None):
        self.base = base
        # I13 phase 2: a square painted on every frame this reader returns (distractor.py). None = off.
        self.distractor = distractor
        # I07: each frame's fovea centre, fovea_xy (T, 2), from the recorded hand position (fovea.py). None = off.
        self.fovea, self._hand = fovea, None
        # streams.prog (I13 S3): one extra later frame of the same episode per clip, 1..later_max
        # clip frames after the clip's last frame, clipped at the episode end. 0 = off.
        self.later_max, self.later_seed = later_max, later_seed
        self.transform = transform  # z-score of non-pixel columns (LeWM's)
        self.clip_indices = base.clip_indices
        self.frameskip, self.num_steps = base.frameskip, base.num_steps
        self.pixel_keys = [c for c in base.column_names if c.startswith("pixels") and c not in base._cache]

    def __len__(self) -> int:
        return len(self.clip_indices)

    def get_dim(self, col: str) -> int:
        return self.base.get_dim(col)

    def frame_rows(self, idx: int) -> list[int]:
        """The recording rows of the frames clip `idx` keeps (one per model step)."""
        ep, start = self.clip_indices[idx]
        g = int(self.base.offsets[ep]) + int(start)
        return [g + k * self.frameskip for k in range(self.num_steps)]

    def later_step(self, idx: int) -> int:
        """How many clip frames after the clip's LAST frame the later frame is: u drawn uniformly
        from 1..later_max by (later_seed, idx) alone, so every epoch, worker and resumed run sees
        the same frame; then clipped so it stays inside the episode (0 = the clip ends there)."""
        ep, start = self.clip_indices[idx]
        u = int(np.random.default_rng([self.later_seed, int(idx)]).integers(1, self.later_max + 1))
        room = (int(self.base.lengths[ep]) - 1 - int(start)) // self.frameskip - (self.num_steps - 1)
        return max(0, min(u, room))

    def __getitem__(self, idx: int) -> dict:
        ep, start = self.clip_indices[idx]
        b = self.base
        # non-pixel columns: swm's own slice code, with pixels left out
        keys = b._keys
        try:
            b._keys = [c for c in keys if c not in self.pixel_keys]
            steps = b._load_slice(ep, start, start + b.span)
        finally:
            b._keys = keys
        rows = self.frame_rows(idx)
        paint, truth = self._painter(int(ep)), {}
        for col in self.pixel_keys:
            d = b.h5_file[col]
            frames = np.stack([d[r] for r in rows])  # one read per kept frame
            steps[col] = torch.from_numpy(paint(frames, rows, truth, "")).permute(0, 3, 1, 2)
        # swm's order: transform per env step, THEN pack actions frameskip-at-a-time
        if self.transform:
            steps = self.transform(steps)
        if "action" in steps:
            steps["action"] = steps["action"].reshape(self.num_steps, -1)
        if self.later_max:
            u = self.later_step(idx)
            row = rows[-1] + u * self.frameskip
            for col in self.pixel_keys:
                later = paint(b.h5_file[col][row][None], [row], truth, "_later")
                steps[f"{col}_later"] = torch.from_numpy(later).permute(0, 3, 1, 2)  # (1, C, H, W)
            steps["later_dt"] = torch.tensor(float(self.num_steps - 1 + u))  # clip frames after frame 0
            if self.fovea is not None:
                steps["fovea_xy_later"] = torch.from_numpy(self.fovea_xy([row]))
        if self.fovea is not None:
            steps["fovea_xy"] = torch.from_numpy(self.fovea_xy(rows))
        steps.update(truth)
        return steps

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_hand"] = None  # re-read in each worker rather than copied through a pipe
        return state

    def fovea_xy(self, rows) -> np.ndarray:
        """Fovea centres (n, 2) of these recording rows. The hand column (~2M x 3 numbers on Cube)
        is read whole once per process, then indexed."""
        if self._hand is None:
            self.base._open()
            col = self.fovea.column
            if col not in self.base.h5_file:
                raise KeyError(f"data.fovea: the recording has no {col!r} column (the hand position)")
            hand = np.asarray(self.base.h5_file[col][:], dtype=np.float64)
            check_hand_column(hand, col)
            self._hand = hand
        return self.fovea.xy(self._hand[np.asarray(rows)])

    def _painter(self, ep: int):
        """frames (n, H, W, C) at recording rows -> frames with the distractor painted; records the
        ground truth (distractor_xy, distractor_rgb, per frame) into `truth`. Identity when off."""
        if self.distractor is None:
            return lambda frames, rows, truth, tag: frames
        off = int(self.base.offsets[ep])

        def paint(frames, rows, truth, tag):
            out, xy, rgb = self.distractor.apply(frames, ep, np.asarray(rows) - off)
            truth[f"distractor_xy{tag}"], truth[f"distractor_rgb{tag}"] = torch.from_numpy(xy), torch.from_numpy(rgb)
            return out

        return paint


def check_hand_column(hand: np.ndarray, col: str) -> None:
    """I07 fovea: every row of the hand column must be finite. One NaN row would make a whole
    batch's notes NaN (the projector's BatchNorm mixes the batch), so refuse at load, naming rows."""
    bad = np.flatnonzero(~np.isfinite(hand.reshape(len(hand), -1)).all(-1))
    if len(bad):
        raise ValueError(f"data.fovea: column {col!r} has {len(bad)} non-finite row(s), first rows "
                         f"{bad[:5].tolist()}; the fovea needs a finite hand position on every frame")


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_pixels(x: torch.Tensor, img_size: int) -> torch.Tensor:
    """LeWM's image preprocessing, on whatever device x is on.

    Same ops as get_img_preprocessor: uint8 -> float in [0, 1] -> ImageNet
    normalize -> bilinear antialiased resize of the short side to img_size.
    x: uint8 (..., C, H, W). Float input is returned unchanged (already done)."""
    if x.dtype != torch.uint8:
        return x
    from torchvision.transforms.v2 import functional as TF

    lead, (c, h, w) = x.shape[:-3], x.shape[-3:]
    x = x.reshape(-1, c, h, w).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    if min(h, w) != img_size:
        x = TF.resize(x, img_size, interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    return x.reshape(*lead, *x.shape[-3:])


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


class EpochSampler(Sampler):
    """Training order: one random permutation per epoch, a pure function of
    (seed, epoch), plus `skip` to start partway into an epoch.

    Why not torch's RandomSampler: its order depends on how often the DataLoader
    has drawn from its generator, and with persistent_workers a fresh loader
    (after a restart) draws once more than a long-running one. A resumed run
    would then see different batches. Here the trainer calls set_epoch(epoch,
    skip) before each epoch; a resumed run redraws the same permutation and skips
    the batches already done without loading them."""

    def __init__(self, n: int, seed: int, shuffle: bool = True):
        self.n, self.seed, self.shuffle = n, seed, shuffle
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator().manual_seed(int(np.random.SeedSequence([self.seed, self.epoch]).generate_state(1)[0]))
            order = torch.randperm(self.n, generator=g).tolist()
        else:
            order = list(range(self.n))
        yield from order[self.skip :]


def train_loader(dataset, seed: int, shuffle: bool = True, **loader_kw) -> DataLoader:
    """Training DataLoader: EpochSampler order, full batches only. (The loader's
    own generator only seeds the workers.)"""
    return DataLoader(
        dataset,
        sampler=EpochSampler(len(dataset), seed, shuffle),
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        **loader_kw,
    )


def build_data(cfg: DictConfig, dataset=None, val_episodes=None) -> Data:
    """val_episodes: hold out exactly these episodes instead of drawing the split here
    (the sleep phase: its longer clips must keep the source run's held-out episodes)."""
    roll = cfg.get("rollout")
    if dataset is None and roll and int(roll.k) > 1:
        # rollout.k > 1 trains on clips of history_size + k frames, but holds out the episodes
        # of the ordinary clips: the split the eval and every other run use. (Longer clips drop
        # short episodes, and the split, drawn over episodes with a clip, would reshuffle.)
        if val_episodes is None:
            short = np.asarray(load_dataset(cfg).clip_indices)[:, 0]
            _, vi, _, _ = episode_split(short, cfg.data.train_split, cfg.data_seed)
            val_episodes = np.unique(short[vi])
        long = cfg.copy()
        long.num_preds = cfg.num_preds + int(roll.k) - 1
        dataset = load_dataset(long)
    dataset = dataset if dataset is not None else load_dataset(cfg)
    clip_episode = np.asarray(dataset.clip_indices)[:, 0]
    if val_episodes is None:
        train_idx, val_idx, n_tr, n_va = episode_split(
            clip_episode, cfg.data.train_split, cfg.data_seed
        )
    else:
        is_val = np.isin(clip_episode, val_episodes)
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        n_tr, n_va = len(np.unique(clip_episode[train_idx])), len(np.unique(clip_episode[val_idx]))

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

    train = train_loader(
        Subset(dataset, train_idx.tolist()), cfg.seed, worker_init_fn=_seed_worker, **loader_kw
    )
    val = DataLoader(
        Subset(dataset, val_idx.tolist()),
        shuffle=False,
        drop_last=False,
        worker_init_fn=_seed_worker,
        **loader_kw,
    )
    return Data(train, val, dataset.get_dim("action"), n_tr, n_va)
