"""I21: a learned first guess for the CEM planner ("habit proposes, planner refines").

The planner (cube_planning.run_planning) searches for 25 env actions by CEM: it samples 300 plans around a
mean, keeps the best 30, moves the mean to them, 30 times. LeWM starts that mean at all zeros, i.e. "no
idea". On plain SIGReg (none-s0), starting it at the expert's recorded plan instead reached 97.5% success vs
64% (NOT A SCORE: the expert plan is ground truth), and doubling CEM's iterations did not help: the search
mostly fails by starting in the wrong basin, not by running out of steps.

Here a small network learns to make that first guess from what the planner already has: the note of the
current frame and the note of the goal frame -> a whole plan (horizon x block*action_dim numbers in the
planner's normalised action space). It is trained by plain regression on the expert's recorded actions,
on FROZEN notes of the world model (the world model is never changed), using TRAINING episodes only.

Leakage rules (enforced, not just documented):
- the head never sees a validation episode: train_proposal refuses if a training episode is in the
  excluded (validation) set, and records the excluded ids so the planner can check its start rows are
  all among them;
- the action normalisation is the planner's own (StandardScaler over the whole recorded action column,
  exactly as run_planning fits it); the planner refuses a head whose normalisation does not match;
- the head records a fingerprint of the encoder (the note of a fixed synthetic image); the planner
  refuses a head trained on another model's notes.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

MODES = ("init", "only", "shuffled", "shuffled_goal", "zero")
SHUFFLED = ("shuffled", "shuffled_goal")  # modes that borrow a partner env's notes
NO_SEARCH = ("only", "zero")  # modes that execute a plan without calling CEM
AUDIT_COLS = ("cost_head_0", "cost_cem_0", "cost_head_1", "cost_cem_1")  # mode 'init': per env, solves 0 and 1


# ----------------------------------------------------------------------------- the head


class ProposalHead(nn.Module):
    """(current note, goal note) -> plan (n, horizon, act_dim). The notes are standardised with the
    training notes' mean/std (buffers, saved with the weights). No batch norm or dropout: an env's plan
    depends on its own notes only."""

    def __init__(self, note_dim: int = 192, horizon: int = 5, act_dim: int = 25, hidden: int = 512,
                 depth: int = 3):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.note_dim, self.horizon, self.act_dim = int(note_dim), int(horizon), int(act_dim)
        self.hidden, self.depth = int(hidden), int(depth)
        layers, d = [], 2 * self.note_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, self.horizon * self.act_dim))
        self.net = nn.Sequential(*layers)
        self.register_buffer("in_mean", torch.zeros(2 * self.note_dim))
        self.register_buffer("in_std", torch.ones(2 * self.note_dim))
        self.meta: dict = {}

    def forward(self, cur: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        if cur.shape[-1] != self.note_dim or goal.shape[-1] != self.note_dim:
            raise ValueError(f"notes must be {self.note_dim}-d, got {tuple(cur.shape)} and {tuple(goal.shape)}")
        x = (torch.cat([cur, goal], -1) - self.in_mean) / self.in_std
        return self.net(x).reshape(*cur.shape[:-1], self.horizon, self.act_dim)

    def config(self) -> dict:
        return {"note_dim": self.note_dim, "horizon": self.horizon, "act_dim": self.act_dim,
                "hidden": self.hidden, "depth": self.depth}


# ----------------------------------------------------------------------------- training data


def episodes_hash(episodes) -> str:
    e = np.unique(np.asarray(list(episodes), dtype=np.int64))
    return hashlib.sha256(e.tobytes()).hexdigest()[:16]


def action_scaler(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The planner's action normalisation: sklearn StandardScaler over every recorded action row without a
    NaN (run_planning fits process['action'] exactly so). Returns (mean_, scale_)."""
    from sklearn.preprocessing import StandardScaler

    a = np.asarray(actions)
    sc = StandardScaler().fit(a[~np.isnan(a).any(axis=1)])
    return sc.mean_.astype(np.float64), sc.scale_.astype(np.float64)


def expert_targets(actions: np.ndarray, rows, mean, scale, horizon: int, block: int) -> np.ndarray:
    """The expert's next horizon*block actions from each row, normalised and laid out exactly like
    cube_planning.expert_action_plan: (n, horizon, block * action_dim), time-major within a block."""
    rows = np.asarray(rows, dtype=np.int64)
    idx = (rows[:, None] + np.arange(horizon * block)).reshape(-1)
    a = (np.asarray(actions, np.float64)[idx] - mean) / scale
    return a.astype(np.float32).reshape(len(rows), horizon, -1)


def pair_starts(ep_len: int, stride: int, goal_offset: int, plan_steps: int) -> np.ndarray:
    """Start steps of one episode the planner could sample (step <= len - goal_offset - 1, as run_planning's
    sampler), every `stride`-th, whose plan_steps expert actions are all recorded (the last action of an
    episode is NaN, so start + plan_steps - 1 <= len - 2)."""
    last = min(int(ep_len) - goal_offset - 1, int(ep_len) - plan_steps - 1)
    return np.arange(0, last + 1, stride) if last >= 0 else np.zeros(0, np.int64)


def choose_episodes(ep_len, episodes, stride: int, goal_offset: int, plan_steps: int, max_pairs: int | None,
                    seed: int) -> np.ndarray:
    """A seeded random subset of `episodes` holding at least max_pairs pairs (all if None), sorted. Capping
    by episodes keeps the encoding cost (the slow part) proportional to the pairs actually used."""
    episodes = np.asarray(episodes, dtype=np.int64)
    if max_pairs is None:
        return np.sort(episodes)
    order = np.random.default_rng(seed).permutation(episodes)
    counts = np.array([len(pair_starts(ep_len[e], stride, goal_offset, plan_steps)) for e in order])
    k = int(np.searchsorted(np.cumsum(counts), max_pairs)) + 1
    return np.sort(order[:k])


def frame_rows(ep_len, ep_offset, episodes, stride: int) -> np.ndarray:
    """The h5 rows encode_frames_h5 reads for these episodes: every `stride`-th frame, episode by episode."""
    eps = np.asarray(episodes, dtype=np.int64)
    if len(eps) == 0:
        return np.zeros(0, np.int64)
    return np.concatenate([int(ep_offset[e]) + np.arange(0, int(ep_len[e]), stride) for e in eps]).astype(np.int64)


def split_episodes(ep_len, val_episodes, train_episodes=None) -> tuple[np.ndarray, np.ndarray]:
    """(training episodes, held-out episodes) for the head, with the leakage checks. Training = every
    recorded episode not held out (or `train_episodes`, which must not touch the held-out ones)."""
    val = np.unique(np.asarray(list(val_episodes), dtype=np.int64))
    if len(val) == 0:
        raise ValueError("no validation episodes given: the head must be trained with them held out")
    all_eps = np.arange(len(ep_len))
    if not np.isin(val, all_eps).all():
        raise ValueError("some validation episodes are not in the recording")
    if train_episodes is None:
        train_episodes = np.setdiff1d(all_eps, val)
    train = np.unique(np.asarray(list(train_episodes), dtype=np.int64))
    leak = np.intersect1d(train, val)
    if len(leak):
        raise ValueError(f"{len(leak)} validation episodes are in the training set (e.g. {leak[:5].tolist()}); "
                         "the head must never see a held-out episode")
    return train, val


def encoded_episodes(ep_len, val_episodes, *, stride: int, goal_offset: int, horizon: int, block: int,
                     max_pairs: int | None, val_pairs: int | None, seed: int,
                     train_episodes=None) -> tuple[np.ndarray, np.ndarray]:
    """The episodes train_proposal encodes: (training ones, held-out ones), each capped by choose_episodes
    with the head's seed. One function for train_proposal and proposal_rows, so a frame cache built from
    proposal_rows holds exactly the frames training will ask for."""
    train, val = split_episodes(ep_len, val_episodes, train_episodes)
    plan_steps = horizon * block
    return (choose_episodes(ep_len, train, stride, goal_offset, plan_steps, max_pairs, seed),
            choose_episodes(ep_len, val, stride, goal_offset, plan_steps, val_pairs, seed))


def proposal_rows(h5_path, val_episodes, *, stride: int = 5, goal_offset: int = 25, horizon: int = 5,
                  block: int = 5, max_pairs: int | None = 200_000, val_pairs: int | None = 20_000, seed: int = 0,
                  train_episodes=None) -> np.ndarray:
    """Sorted, unique h5 rows whose frames train_proposal (same arguments) will encode, training and
    held-out together: the rows to put in a frame cache (frame_cache.FrameCache). Reads only ep_len and
    ep_offset from the h5, so it is instant."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(Path(h5_path).expanduser(), "r") as f:
        ep_len, ep_offset = f["ep_len"][:], f["ep_offset"][:]
    tr, va = encoded_episodes(ep_len, val_episodes, stride=stride, goal_offset=goal_offset, horizon=horizon,
                              block=block, max_pairs=max_pairs, val_pairs=val_pairs, seed=seed,
                              train_episodes=train_episodes)
    return np.unique(np.concatenate([frame_rows(ep_len, ep_offset, tr, stride),
                                     frame_rows(ep_len, ep_offset, va, stride)]))


def build_pairs(z: np.ndarray, rows: np.ndarray, ep_len, ep_offset, episodes, actions, mean, scale, *,
                stride: int, goal_offset: int, horizon: int, block: int) -> dict:
    """(current note, goal note, expert plan) for every pair (row r, goal row r + goal_offset) of the given
    episodes. z/rows: notes of the encoded rows (encode_frames_h5 with the same stride)."""
    if goal_offset % stride:
        raise ValueError(f"goal_offset {goal_offset} must be a multiple of the frame stride {stride} "
                         "(the goal frame must be among the encoded frames)")
    rows = np.asarray(rows, dtype=np.int64)
    if not (np.diff(rows) > 0).all():
        raise ValueError("encoded rows must be increasing")
    plan_steps = horizon * block
    r, ep = [], []
    for e in np.asarray(episodes, dtype=np.int64):
        s = pair_starts(ep_len[e], stride, goal_offset, plan_steps)
        r.append(int(ep_offset[e]) + s)
        ep.append(np.full(len(s), e))
    r = np.concatenate(r) if r else np.zeros(0, np.int64)
    ep = np.concatenate(ep) if ep else np.zeros(0, np.int64)
    ci, gi = np.searchsorted(rows, r), np.searchsorted(rows, r + goal_offset)
    ok = (ci < len(rows)) & (gi < len(rows))
    ok[ok] &= (rows[ci[ok]] == r[ok]) & (rows[gi[ok]] == r[ok] + goal_offset)
    if not ok.all():
        raise ValueError(f"{int((~ok).sum())} pair frames were not encoded")
    target = expert_targets(actions, r, mean, scale, horizon, block)
    fin = np.isfinite(target).all(axis=(1, 2))
    return {"cur": z[ci[fin]], "goal": z[gi[fin]], "target": target[fin], "row": r[fin], "episode": ep[fin]}


# ----------------------------------------------------------------------------- fitting


def fit_head(cur, goal, target, *, hidden: int = 512, depth: int = 3, epochs: int = 30, batch: int = 1024,
             lr: float = 1e-3, weight_decay: float = 1e-4, seed: int = 0, device="cpu", log=print) -> ProposalHead:
    """MSE regression of the expert plan on (current note, goal note). AdamW, cosine learning rate."""
    cur, goal, target = (torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in (cur, goal, target))
    n, horizon, act_dim = target.shape
    if len(cur) != n or len(goal) != n or n == 0:
        raise ValueError(f"need matching, non-empty inputs (cur {len(cur)}, goal {len(goal)}, target {n})")
    torch.manual_seed(seed)
    head = ProposalHead(cur.shape[1], horizon, act_dim, hidden, depth)
    x = torch.cat([cur, goal], 1)
    head.in_mean.copy_(x.mean(0))
    head.in_std.copy_(x.std(0).clamp_min(1e-6))
    head.to(device).train()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm, tot = torch.randperm(n, generator=g), 0.0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            loss = (head(cur[b].to(device), goal[b].to(device)) - target[b].to(device)).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b)
        if ep == 0 or ep == epochs - 1 or (ep + 1) % 10 == 0:
            log(f"  proposal head epoch {ep + 1}/{epochs}: train mse {tot / n:.4f}")
    return head.eval().requires_grad_(False)


@torch.no_grad()
def regression_report(head: ProposalHead, cur, goal, target, train_mean) -> dict:
    """Per-number MSE of the head vs two baselines: the training targets' mean (a habit with no inputs)
    and zeros (where the blind planner starts). r2 = 1 - mse / mse_mean."""
    dev = next(head.parameters()).device
    t = np.asarray(target, np.float64)
    if len(t) == 0:
        return {"n": 0}
    pred = np.concatenate([head(torch.as_tensor(np.asarray(cur[i:i + 4096]), dtype=torch.float32, device=dev),
                                torch.as_tensor(np.asarray(goal[i:i + 4096]), dtype=torch.float32, device=dev))
                           .cpu().numpy() for i in range(0, len(t), 4096)]).astype(np.float64)
    mse = float(((pred - t) ** 2).mean())
    mse_mean = float(((np.asarray(train_mean, np.float64) - t) ** 2).mean())
    mse_zero = float((t ** 2).mean())
    first = float(((pred[:, 0] - t[:, 0]) ** 2).mean())  # the first block: what the planner executes first
    return {"n": int(len(t)), "mse": mse, "mse_mean_baseline": mse_mean, "mse_zero_baseline": mse_zero,
            "r2_vs_mean": 1.0 - mse / mse_mean if mse_mean > 0 else float("nan"),
            "mse_block1": first, "mse_block1_mean_baseline": float(((np.asarray(train_mean, np.float64)[0] - t[:, 0]) ** 2).mean())}


# ----------------------------------------------------------------------------- encoder fingerprint


def fingerprint_image(img_size: int) -> torch.Tensor:
    """A fixed synthetic frame (1, 1, 3, S, S), already in the encoder's normalised input space."""
    s = torch.linspace(-1.5, 1.5, int(img_size))
    y, x = torch.meshgrid(s, s, indexing="ij")
    img = torch.stack([torch.sin(3 * x) + y, torch.cos(2 * y) - x, x * y])
    return img[None, None]


@torch.no_grad()
def encoder_fingerprint(model, img_size: int) -> np.ndarray:
    p = next(model.parameters())
    out = model.encode({"pixels": fingerprint_image(img_size).to(p.device, p.dtype)})["emb"]
    return out.reshape(-1).float().cpu().numpy()


def check_fingerprint(meta: dict, model) -> None:
    ref = np.asarray(meta["encoder_fingerprint"], np.float64)
    got = encoder_fingerprint(model, int(meta["img_size"])).astype(np.float64)
    if got.shape != ref.shape or np.linalg.norm(got - ref) > 1e-3 * max(np.linalg.norm(ref), 1e-6):
        raise ValueError("the proposal head was trained on another model's notes (encoder fingerprint differs); "
                         "train it on this checkpoint")


# ----------------------------------------------------------------------------- random-encoder control


ENCODER_PARTS = ("encoder", "projector")  # what JEPA.encode runs to make a note: ViT CLS token -> projector MLP


@torch.no_grad()
def randomize_encoder(model, seed: int) -> list[str]:
    """Control: re-initialise the parts that make the note (model.encoder + model.projector) the way an
    untrained model of the same architecture starts, under torch.manual_seed(seed): reset_parameters() on
    every submodule that has one (Linear, Conv2d, LayerNorm, BatchNorm incl. its running statistics), and
    normal(0, 0.02) for the remaining bare parameters (the ViT's CLS token, position embeddings, mask
    token). The predictor and action encoder are left as trained (planning modes that use them are refused
    with a random encoder). Done on CPU, so the same seed gives the same weights on any machine. Returns the
    names of the parameters re-initialised."""
    mods = []
    for part in ENCODER_PARTS:
        mod = getattr(model, part, None)
        if mod is None:
            raise AttributeError(f"model has no .{part}: cannot re-initialise its note-making parts")
        mods.append((part, mod, next(mod.parameters()).device))
    torch.manual_seed(int(seed))
    touched = []
    for part, mod, dev in mods:
        mod.to("cpu")
        for m in mod.modules():
            if callable(getattr(m, "reset_parameters", None)):
                m.reset_parameters()
        for m in mod.modules():
            if not callable(getattr(m, "reset_parameters", None)):
                for prm in m.parameters(recurse=False):
                    prm.normal_(0.0, 0.02)
        mod.to(dev)
        touched += [f"{part}.{n}" for n, _ in mod.named_parameters()]
    return touched


# ----------------------------------------------------------------------------- train on a recording


def run_val_episodes(run_dir, h5_path) -> tuple:
    """(run config, the trainer's validation episodes) for a run folder, computed as proposal_eval does
    (ev.val_episodes on the run's own data split, the recording at h5_path)."""
    from omegaconf import OmegaConf

    from . import evaluation as ev
    from .data import load_dataset

    cfg = OmegaConf.load(Path(run_dir) / "config.yaml")
    cfg.data.dataset.name = str(h5_path)
    if cfg.get("surprise"):
        cfg.surprise.enabled = False  # weights only matter for training
    return cfg, ev.val_episodes(load_dataset(cfg), cfg)



def train_proposal(model, h5_path, val_episodes, out_dir, *, run_name: str, checkpoint: str, img_size: int,
                   goal_offset: int = 25, horizon: int = 5, block: int = 5, stride: int = 5,
                   max_pairs: int | None = 200_000, val_pairs: int | None = 20_000, train_episodes=None,
                   hidden: int = 512, depth: int = 3, epochs: int = 30, batch: int = 1024, lr: float = 1e-3,
                   seed: int = 0, device="cpu", encode_batch: int = 256, frame_cache=None,
                   random_init: int | None = None, log=print) -> tuple[ProposalHead, dict]:
    """Train the head on the frozen notes of `model` (eval mode, never updated) and write
    <out_dir>/proposal_head.pt + proposal_head.json. Training episodes = every recorded episode not in
    val_episodes (or `train_episodes`, which must not touch val_episodes). Frames are encoded every
    `stride` rows, episode batch by batch (encode_frames_h5), so pixels are never all in memory.
    frame_cache: a frame_cache.FrameCache (or its directory) holding at least proposal_rows(...) with the
    same arguments; frames are read from it instead of decoding the h5 (same frames, much faster).
    random_init: only RECORDED in the meta (the caller re-initialised the encoder with randomize_encoder
    under this seed), so a random-encoder head can never be mistaken for a trained-encoder one."""
    import h5py
    import hdf5plugin  # noqa: F401

    from .evaluation import encode_frames_h5

    if frame_cache is not None and not hasattr(frame_cache, "positions"):
        from .frame_cache import FrameCache

        frame_cache = FrameCache(frame_cache)
    with h5py.File(Path(h5_path).expanduser(), "r") as f:
        ep_len, ep_offset = f["ep_len"][:], f["ep_offset"][:]
        actions = f["action"][:]
    train_eps, val_eps = encoded_episodes(ep_len, val_episodes, stride=stride, goal_offset=goal_offset,
                                          horizon=horizon, block=block, max_pairs=max_pairs, val_pairs=val_pairs,
                                          seed=seed, train_episodes=train_episodes)
    val = split_episodes(ep_len, val_episodes, train_episodes)[1]
    if frame_cache is not None:  # fail now, not after an hour of training, if a frame is missing
        frame_cache.positions(np.concatenate([frame_rows(ep_len, ep_offset, e, stride) for e in (train_eps, val_eps)]))
    mean, scale = action_scaler(actions)
    kw = dict(stride=stride, goal_offset=goal_offset, horizon=horizon, block=block)

    def encode(eps, cap, tag):
        d = encode_frames_h5(model, h5_path, eps, stride, img_size, device, batch=encode_batch, columns=(),
                             pixels=frame_cache)
        rows = frame_rows(ep_len, ep_offset, eps, stride)
        p = build_pairs(d["z"], rows, ep_len, ep_offset, eps, actions, mean, scale, **kw)
        if cap is not None and len(p["row"]) > cap:
            keep = np.sort(np.random.default_rng(seed + 1).choice(len(p["row"]), cap, replace=False))
            p = {k: v[keep] for k, v in p.items()}
        log(f"  proposal {tag}: {len(p['row'])} pairs from {len(np.unique(p['episode']))} episodes")
        return p

    tr = encode(train_eps, max_pairs, "train")
    if np.isin(tr["episode"], val).any():  # cannot happen; guards future edits
        raise AssertionError("a training pair comes from a validation episode")
    head = fit_head(tr["cur"], tr["goal"], tr["target"], hidden=hidden, depth=depth, epochs=epochs, batch=batch,
                    lr=lr, seed=seed, device=device, log=log)
    train_mean = tr["target"].mean(0)
    va = encode(val_eps, val_pairs, "held-out")
    report = {"train": regression_report(head, tr["cur"], tr["goal"], tr["target"], train_mean),
              "heldout": regression_report(head, va["cur"], va["goal"], va["target"], train_mean)}
    meta = {"idea": "I21 CEM proposal head", "run_name": run_name, "checkpoint": str(checkpoint),
            "h5": str(h5_path), "img_size": int(img_size), "goal_offset": int(goal_offset), "horizon": int(horizon),
            "block": int(block), "stride": int(stride), "max_pairs": max_pairs, "val_pairs": val_pairs,
            "seed": int(seed), "epochs": int(epochs), "lr": lr, "batch": int(batch), "head": head.config(),
            "random_init": None if random_init is None else int(random_init),
            "action_mean": mean.tolist(), "action_scale": scale.tolist(),
            "action_norm": "sklearn StandardScaler over all non-NaN recorded action rows (= run_planning's)",
            "train_episodes_n": int(len(np.unique(tr["episode"]))), "train_episodes_hash": episodes_hash(tr["episode"]),
            "train_pairs": int(len(tr["row"])), "excluded_episodes_n": int(len(val)),
            "excluded_episodes_hash": episodes_hash(val), "excluded_episodes": val.tolist(),
            "encoder_fingerprint": encoder_fingerprint(model, img_size).tolist(), "regression": report}
    head.meta = meta
    save_proposal(head, out_dir)
    return head, meta


def save_proposal(head: ProposalHead, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": head.config(), "state_dict": {k: v.cpu() for k, v in head.state_dict().items()}},
               out / "proposal_head.pt")
    (out / "proposal_head.json").write_text(json.dumps(head.meta, indent=1))
    return out / "proposal_head.pt"


def load_proposal(path, device="cpu") -> ProposalHead:
    """proposal_head.pt (proposal_head.json next to it) -> head in eval mode, with .meta."""
    p = Path(path)
    state = torch.load(p, map_location="cpu", weights_only=False)
    head = ProposalHead(**state["config"])
    head.load_state_dict(state["state_dict"])
    head.meta = json.loads((p.parent / "proposal_head.json").read_text())
    return head.to(device).eval().requires_grad_(False)


# ----------------------------------------------------------------------------- planner side


def check_proposal_fits(meta: dict, *, horizon: int, block: int, goal_offset: int, action_mean, action_scale,
                        start_episodes) -> None:
    """Refuse a head that does not fit this planner: other plan shape or goal offset, another action
    normalisation, or start rows outside the episodes it was trained without."""
    for k, v in (("horizon", horizon), ("block", block), ("goal_offset", goal_offset)):
        if int(meta[k]) != int(v):
            raise ValueError(f"proposal head was trained with {k}={meta[k]}, the planner uses {v}")
    m, s = np.asarray(meta["action_mean"]), np.asarray(meta["action_scale"])
    if m.shape != np.shape(action_mean) or not (np.allclose(m, action_mean, rtol=1e-4, atol=1e-6)
                                                and np.allclose(s, action_scale, rtol=1e-4, atol=1e-6)):
        raise ValueError("proposal head's action normalisation differs from the planner's")
    if start_episodes is None:
        raise ValueError("a proposal head must be scored on held-out start rows: pass start_episodes "
                         "(the head was trained on every other episode)")
    outside = np.setdiff1d(np.asarray(start_episodes), np.asarray(meta["excluded_episodes"]))
    if len(outside):
        raise ValueError(f"{len(outside)} start episodes were not held out from the proposal head's training "
                         f"(e.g. {outside[:5].tolist()})")


@torch.no_grad()
def planner_notes(model, info_dict: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Notes of the current frame and of the goal frame, per env, from the planner's (prepared) info dict,
    the way LeWM's get_cost encodes them (last frame of the history). One env at a time, like the
    planner's batch_size-1 scoring, so an env's notes never depend on which envs share its solve."""
    p = next(model.parameters())
    cur, goal = [], []
    for i in range(len(info_dict["pixels"])):
        for key, out in (("pixels", cur), ("goal", goal)):
            x = torch.as_tensor(info_dict[key][i:i + 1]).to(p.device, p.dtype)
            out.append(model.encode({"pixels": x})["emb"][:, -1].float())
    return torch.cat(cur), torch.cat(goal)


def _ids(info_dict, key) -> np.ndarray:
    v = info_dict[key]
    v = v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
    return v.reshape(len(v), -1)[:, -1].astype(np.int64)


def derangement(keys: list, episodes: np.ndarray, seed: int) -> dict:
    """A fixed partner for each env of a batch: never itself, and from another episode whenever possible."""
    n = len(keys)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(1000):
        p = rng.permutation(n)
        if (p == np.arange(n)).any():
            continue
        if best is None:
            best = p
        if (episodes[p] != episodes).all():
            best = p
            break
    if best is None:
        best = np.roll(np.arange(n), 1)
    return {keys[i]: keys[int(best[i])] for i in range(n)}


class ProposalInit:
    """Wraps solver.solve so EVERY solve starts from the head's plan (it replaces the policy's warm start).

    mode 'init':     CEM's initial mean = head(current note, goal note) per env; CEM refines as usual.
                     Also audits every solve (AUDIT_COLS): the model's cost of the head's plan and of the plan
                     CEM returns (what gets executed), per env, for its first and second solve. Diagnostic
                     only: it never changes the plan.
    mode 'only':     pure imitation control: the head's plan is executed, no CEM search (solve not called).
    mode 'zero':     do-nothing control: an all-zero plan in the planner's normalised action space, i.e. the
                     recorded actions' MEAN action every step (near "hold still", not exactly: each channel sits
                     at its average), executed without CEM, like 'only'.
                     Needs the head only for its output shape. What does a plan that ignores the frames score?
    mode 'shuffled': control: CEM starts from the head's plan for ANOTHER env of the batch (fixed partner,
                     another episode when possible; its latest notes). Tests whether the proposal carries
                     episode/goal information or is just an average motion. Needs >= 2 envs per batch.
    mode 'shuffled_goal': control: each env keeps its OWN current note, only the goal note is the partner's
                     (same partner rule and fallback as 'shuffled'). Tests whether the proposal uses the goal:
                     if it does as well as 'init', the head plans from the current frame alone.
    Must wrap OUTSIDE EpisodeSeeding: it hands a full-batch (n, horizon, D) mean, which EpisodeSeeding
    slices per env; the plans are computed one env at a time, so 'init' and 'only' are batch independent.
    n_envs: the batch size; the audit's env order is the order of the first solve (every env replans at
    t=0, like PlanAudit). Envs are identified across solves by (goal_ep_idx, goal_step_idx)."""

    KEYS = ("goal_ep_idx", "goal_step_idx")

    def __init__(self, head: ProposalHead, model, mode: str = "init", seed: int = 0, n_envs: int | None = None):
        if mode not in MODES:
            raise ValueError(f"proposal_mode must be one of {MODES}, got {mode!r}")
        self.head, self.model, self.mode, self.seed = head, model, mode, int(seed)
        self.partner, self.cache = None, {}
        self.solves = 0
        self.n_envs = n_envs
        self.audit_keys, self.audit_costs = None, {}  # env order; env key -> [(cost_head, cost_cem) per solve]

    @torch.no_grad()
    def plans(self, info_dict: dict) -> torch.Tensor:
        if self.mode == "zero":  # no notes needed: the same plan whatever the frames
            n = len(info_dict["pixels"])
            return torch.zeros(n, self.head.horizon, self.head.act_dim)
        cur, goal = planner_notes(self.model, info_dict)
        if self.mode in SHUFFLED:
            missing = [k for k in self.KEYS if k not in info_dict]
            if missing:
                raise KeyError(f"shuffled proposals need {missing} in the planner's info dict")
            keys = list(zip(*(_ids(info_dict, k).tolist() for k in self.KEYS)))
            if self.partner is None:  # the batch's first solve: every env replans
                if len(keys) < 2:
                    raise ValueError(f"proposal_mode={self.mode!r} needs at least 2 envs per batch")
                self.partner = derangement(keys, np.array([k[0] for k in keys]), self.seed)
            for i, k in enumerate(keys):
                self.cache[k] = (cur[i], goal[i])
            try:
                src = [self.cache[self.partner[k]] for k in keys]
            except KeyError as e:
                raise ValueError(f"env {e} was not in the batch's first solve") from None
            goal = torch.stack([g for _, g in src])
            if self.mode == "shuffled":  # shuffled_goal keeps each env's own current note
                cur = torch.stack([c for c, _ in src])
        dev = next(self.head.parameters()).device
        out = [self.head(cur[i:i + 1].to(dev), goal[i:i + 1].to(dev)) for i in range(len(cur))]
        return torch.cat(out).float().cpu()

    @torch.no_grad()
    def audit(self, solver, info_dict: dict, head_plan: torch.Tensor, cem_plan: torch.Tensor) -> None:
        """The planner's own cost (model.get_cost, called as CEM and PlanAudit call it: one env at a time,
        info values expanded to (1, candidates, ...)) of the head's plan and of CEM's returned plan."""
        if any(k not in info_dict for k in self.KEYS):
            return  # no way to tell envs apart across solves: leave the columns NaN
        keys = list(zip(*(_ids(info_dict, k).tolist() for k in self.KEYS)))
        if self.audit_keys is None and (self.n_envs is None or len(keys) == self.n_envs):
            self.audit_keys = keys
        dev, dt = getattr(solver, "device", "cpu"), getattr(solver, "dtype", torch.float32)
        cand = torch.stack([head_plan.to(dev, dt), cem_plan.to(dev, dt)], 1)  # (n, 2, horizon, D)
        for i, k in enumerate(keys):
            infos = {}
            for name, v in info_dict.items():
                if torch.is_tensor(v):
                    v = v[i:i + 1].to(dev, dt if v.is_floating_point() else None)
                    infos[name] = v.unsqueeze(1).expand(1, 2, *v.shape[1:])
                elif isinstance(v, np.ndarray):
                    infos[name] = np.repeat(v[i:i + 1][:, None], 2, axis=1)
            c = self.model.get_cost(infos, cand[i:i + 1]).float().cpu().numpy().reshape(-1)
            self.audit_costs.setdefault(k, []).append((float(c[0]), float(c[1])))

    def audit_result(self) -> dict:
        """AUDIT_COLS per env, in the order of the first solve; NaN where a solve did not happen (an env
        that succeeded before the replan) or nothing was audited."""
        n = self.n_envs if self.n_envs is not None else len(self.audit_keys or [])
        out = {c: np.full(n, np.nan) for c in AUDIT_COLS}
        for i, k in enumerate(self.audit_keys or []):
            for j, (ch, cc) in enumerate(self.audit_costs.get(k, [])[:2]):
                out[f"cost_head_{j}"][i], out[f"cost_cem_{j}"][i] = ch, cc
        return out

    def wrap(self, solver):
        orig = solver.solve

        def solve(info_dict, init_action=None):
            self.solves += 1
            plan = self.plans(info_dict)
            dt = getattr(solver, "dtype", torch.float32)
            plan = plan.to(dt)
            if self.mode in NO_SEARCH:
                n = len(plan)
                return {"costs": [float("nan")] * n, "actions": plan, "mean": [plan], "var": [torch.zeros_like(plan)]}
            out = orig(info_dict, plan)
            if self.mode == "init":
                self.audit(solver, info_dict, plan, out["actions"])
            return out
        solver.solve = solve
        return solver


# ----------------------------------------------------------------------------- paired comparison


def sign_test(won: int, lost: int) -> float:
    """Exact two-sided sign test (binomial, p = 0.5) on the discordant pairs."""
    n = int(won) + int(lost)
    if n == 0:
        return 1.0
    k = min(int(won), int(lost))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def paired(success, base) -> dict:
    s, b = np.asarray(success, bool), np.asarray(base, bool)
    if s.shape != b.shape:
        raise ValueError("paired comparison needs the same episodes")
    won, lost = int((s & ~b).sum()), int((~s & b).sum())
    return {"n": int(len(s)), "won": won, "lost": lost, "sign_p": sign_test(won, lost),
            "diff": float(s.mean() - b.mean()) if len(s) else float("nan")}


def corruption_report(init: dict, only: dict) -> dict:
    """Does CEM spoil a good proposal? Paired over the same start rows: episodes the head's plan alone
    ('only') solved but CEM starting from it ('init') did not (lost), and the reverse (won). For each lost
    episode, the model's cost of the head's plan vs CEM's plan at the first and second solve (from 'init's
    audit): cem_cheaper = CEM moved to a plan the model scores better (cost_cem_0 < cost_head_0) and that
    plan failed for real, i.e. the search exploited the model. init/only: proposal_eval's per-mode entries
    (rows, success, move_cm, goal_yaw_change_deg; init also 'audit' = AUDIT_COLS lists)."""
    from .cube_planning import subset_masks

    if init["rows"] != only["rows"]:
        raise ValueError("init and only planned other start rows")
    si, so = np.asarray(init["success"], bool), np.asarray(only["success"], bool)
    lost, won = so & ~si, si & ~so
    masks = subset_masks(init["move_cm"], init["goal_yaw_change_deg"])
    n = len(si)
    cost = {c: np.asarray(init.get("audit", {}).get(c, [np.nan] * n), float) for c in AUDIT_COLS}
    eps = []
    for i in np.flatnonzero(lost):
        e = {"row": int(init["rows"][i]), **{c: float(cost[c][i]) for c in AUDIT_COLS}}
        e["cem_cheaper"] = bool(cost["cost_cem_0"][i] < cost["cost_head_0"][i])
        e["must_move"], e["turn_needed"] = bool(masks["must_move"][i]), bool(masks["turn_needed"][i])
        eps.append(e)
    out = {"init_lost_vs_only": int(lost.sum()), "init_won_vs_only": int(won.sum()),
           "lost_cem_cheaper": int(sum(e["cem_cheaper"] for e in eps)), "episodes": eps}
    for name in ("must_move", "turn_needed"):
        m = masks[name]
        out[name] = {"n": int(m.sum()), "init_lost_vs_only": int((lost & m).sum()),
                     "init_won_vs_only": int((won & m).sum()),
                     "lost_cem_cheaper": int(sum(e["cem_cheaper"] for e in eps if e[name]))}
    return out
