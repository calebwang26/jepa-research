"""Scoring one trained world model, the same way for every run (scripts/eval_run.py).

Three measurements, each a plain function so tests can check the maths on fake data:

1. Note health and probes. Encode held-out frames, then ask how much of the true
   state a simple reader can recover from the note (R^2 on held-out episodes).
   Rotation is the variable LeWM drops on Cube (results/phase1/README.md), so the
   rotation targets are the ones that matter; cube position is the control.
2. Dream drift. Start from 3 real notes, then let the predictor imagine k steps
   ahead on its own (feeding back its own guesses) with the real actions. Compare
   with the encoder's notes of the real future frames. A world model that is only
   good one step ahead but drifts fast is useless for planning.
3. Planning (src/jepa_research/cube_planning.py). Real success in the simulator.

Held-out data = the validation episodes the trainer used (same data_seed, so the
same episodes for every run).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from .data import episode_split, prepare_pixels
from .lewm import build_model

# ----------------------------------------------------------------------------- checkpoints


def pick_checkpoint(run_dir: Path) -> Path:
    """The latest finished epoch (weights_epoch_N.pt); resume.pt if no epoch is done yet."""
    ck = Path(run_dir) / "checkpoints"
    epochs = sorted(ck.glob("weights_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if epochs:
        return epochs[-1]
    if (ck / "resume.pt").exists():
        return ck / "resume.pt"
    raise FileNotFoundError(f"no weights_epoch_*.pt or resume.pt in {ck}")


def load_model(source: str | Path, device="cpu") -> tuple[torch.nn.Module, dict]:
    """Load a world model in eval mode, from any of:
    - our weights_epoch_N.pt (state_dict; config.json next to it: LeWM's own format)
    - our resume.pt (training state; the model weights inside it)
    - a Hugging Face repo id such as quentinll/lewm-cube (published models)
    Returns (model, info) where info says what was loaded."""
    p = Path(str(source)).expanduser()
    if p.suffix == ".pt" and p.exists():
        cfg = OmegaConf.create(json.loads((p.parent / "config.json").read_text()))
        model = build_model(cfg)
        state = torch.load(p, map_location="cpu", weights_only=False)
        info = {"checkpoint": str(p)}
        if "model" in state and "opt" in state:  # resume.pt
            info.update(step=int(state["step"]), epoch=int(state["epoch"]),
                        batch_in_epoch=int(state.get("batch_in_epoch", 0)), partial=True)
            state = state["model"]
        else:
            m = re.search(r"weights_epoch_(\d+)", p.stem)
            info.update(epoch=int(m.group(1)) if m else None, partial=False)
        model.load_state_dict(state)
    else:
        from stable_worldmodel.wm.utils import load_pretrained

        model = load_pretrained(str(source))
        info = {"checkpoint": str(source), "partial": False}
    model.interpolate_pos_encoding = True
    return model.to(device).eval().requires_grad_(False), info


def export_weights(model: torch.nn.Module, model_cfg: dict, folder: Path) -> Path:
    """Write weights in LeWM's format (state_dict + config.json) so stable-worldmodel's
    planner can load a model that only exists as resume.pt."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(model_cfg, indent=2))
    torch.save(model.state_dict(), folder / "weights.pt")
    return (folder / "weights.pt").resolve()  # absolute: stable-worldmodel resolves relative names under its cache


# ----------------------------------------------------------------------------- held-out data


def val_episodes(dataset, cfg: DictConfig) -> np.ndarray:
    """Episode ids (rows of ep_len/ep_offset) of the trainer's validation split."""
    clip_episode = np.asarray(dataset.clip_indices)[:, 0]
    _, val_idx, _, _ = episode_split(clip_episode, cfg.data.train_split, cfg.data_seed)
    return np.unique(clip_episode[val_idx])


def drift_clip_indices(dataset, episodes: np.ndarray, n: int, seed: int) -> np.ndarray:
    """A fixed random subset of the long clips that lie in the given episodes."""
    ci = np.asarray(dataset.clip_indices)
    pool = np.flatnonzero(np.isin(ci[:, 0], episodes))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False)).astype(np.int64)


# ----------------------------------------------------------------------------- dream drift


@torch.no_grad()
def open_loop(model, emb: torch.Tensor, act_emb: torch.Tensor, history: int, k_max: int) -> torch.Tensor:
    """Imagine k_max steps from the first `history` real notes, feeding back guesses.

    emb: (B, T, D) real notes, act_emb: (B, T, A) embedded real actions, T >= history + k_max.
    Returns (B, k_max, D): the imagined notes for frames history .. history + k_max - 1.
    Same indexing as LeWM's rollout and training: the prediction for frame j uses the
    notes and actions of frames j-history .. j-1."""
    notes = emb[:, :history]
    out = []
    for k in range(k_max):
        j = history + k
        pred = model.predict(notes[:, -history:], act_emb[:, j - history : j])[:, -1:]
        notes = torch.cat([notes, pred], dim=1)
        out.append(pred)
    return torch.cat(out, dim=1)


class DriftAccumulator:
    """Running sums for normalized drift: mean squared error at each horizon,
    divided by the spread of the real notes (their mean squared distance from the
    average note). 0 = perfect; 1 = no better than always guessing the average note.
    Also scores 'copy the last real note' as a reference."""

    def __init__(self, k_max: int):
        self.k_max = k_max
        self.err = np.zeros(k_max)
        self.copy = np.zeros(k_max)
        self.n = 0
        self.s1, self.s2, self.m = None, 0.0, 0  # for the spread: sum z, sum |z|^2, count

    def add(self, pred: torch.Tensor, real_future: torch.Tensor, last_real: torch.Tensor) -> None:
        """pred, real_future: (B, k, D); last_real: (B, D)."""
        pred, real_future, last_real = (x.double().cpu() for x in (pred, real_future, last_real))
        self.err += (pred - real_future).pow(2).sum(-1).sum(0).numpy()
        self.copy += (last_real[:, None] - real_future).pow(2).sum(-1).sum(0).numpy()
        self.n += len(pred)
        flat = real_future.reshape(-1, real_future.shape[-1])
        self.s1 = flat.sum(0) if self.s1 is None else self.s1 + flat.sum(0)
        self.s2 += float(flat.pow(2).sum())
        self.m += len(flat)

    def spread(self) -> float:
        mean = self.s1 / self.m
        return self.s2 / self.m - float(mean.pow(2).sum())

    def result(self) -> dict:
        s = self.spread()
        return {"model": self.err / self.n / s, "copy_last": self.copy / self.n / s, "spread": s, "n_clips": self.n}


@torch.no_grad()
def imagine_batches(model, loader, history: int, k_max: int, img_size: int, device):
    """For each batch of clips: (real notes (B, T, D), imagined notes (B, k_max, D))."""
    for batch in loader:
        px = batch["pixels"].to(device)
        px = prepare_pixels(px, img_size) if px.dtype == torch.uint8 else px
        act = torch.nan_to_num(batch["action"].to(device).float(), 0.0)  # NaN at episode ends, as in training
        info = {"pixels": px, "action": act}
        if "fovea_xy" in batch:  # I07: the clip frames' fovea centres, from the same reader
            info["fovea_xy"] = batch["fovea_xy"].to(device)
        info = model.encode(info)
        emb, act_emb = info["emb"], info["act_emb"]
        yield emb, open_loop(model, emb, act_emb, history, k_max)


def measure_drift(model, loader, history: int, k_max: int, img_size: int, device) -> dict:
    acc = DriftAccumulator(k_max)
    for emb, pred in imagine_batches(model, loader, history, k_max, img_size, device):
        acc.add(pred, emb[:, history : history + k_max], emb[:, history - 1])
    return acc.result()


# ----------------------------------------------------------------------------- drift in physical units
# Normalized drift divides by the spread of each run's own notes, so two arms with
# differently shaped notes (rank 60 vs 93) are not measured on the same ruler. Here
# a linear reader turns notes into the cube's position (cm) and yaw (degrees), units
# that mean the same for every arm. The reader is fitted on the probe episodes only
# and scored on clips from other held-out episodes, never on the clips it was fitted on.


class StateReader:
    """Ridge map from a note to cube position (m) and cube yaw (as cos 4θ, sin 4θ: a
    cube looks the same every 90 deg), fitted on real notes."""

    def __init__(self, z: np.ndarray, cube_pos: np.ndarray, cube_yaw: np.ndarray):
        from sklearn.linear_model import RidgeCV
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler().fit(z)
        self.ridge = RidgeCV(alphas=np.logspace(-3, 3, 13), alpha_per_target=True).fit(
            self.scaler.transform(z), state_vector(cube_pos, cube_yaw))

    def __call__(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(..., D) notes -> position (..., 3) in m, yaw (...) in radians."""
        lead = z.shape[:-1]
        y = self.ridge.predict(self.scaler.transform(z.reshape(-1, z.shape[-1]))).reshape(*lead, 5)
        return y[..., :3], np.arctan2(y[..., 4], y[..., 3]) / 4


def state_vector(cube_pos: np.ndarray, cube_yaw: np.ndarray) -> np.ndarray:
    pos = np.asarray(cube_pos).reshape(len(cube_pos), -1)[:, :3]
    yaw = np.asarray(cube_yaw).reshape(-1)
    return np.column_stack([pos, np.cos(4 * yaw), np.sin(4 * yaw)])


def clip_states(dataset, idx, h5_path) -> tuple[np.ndarray, np.ndarray]:
    """True cube position (N, T, 3) and yaw (N, T) for the frames of clips `idx`,
    from the same rows the loader reads (FrameClips.frame_rows)."""
    import h5py
    import hdf5plugin  # noqa: F401

    rows = np.array([dataset.frame_rows(int(i)) for i in idx])
    with h5py.File(Path(h5_path).expanduser(), "r") as f:
        pos = f["privileged_block_0_pos"][:]
        yaw = f["privileged_block_0_yaw"][:]
    return pos[rows][..., :3], yaw[rows].reshape(rows.shape)


def yaw_gap_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two cube yaws, up to the cube's 90 deg symmetry, in degrees (0..45)."""
    return np.degrees(fold(a - b, np.pi / 2))


class StateDriftAccumulator:
    """Mean errors, per horizon k, in physical units:
    pos_cm       |read(imagined) - true position|   (a: against the real world)
    pos_self_cm  |read(imagined) - read(real note)| (b: the imagination alone; the reader's own error cancels)
    yaw_self_deg  as pos_self, for cube yaw (secondary: yaw is read much less well than position)
    Each with copy_last (the last real note, read) as the reference; pos_cm also with
    `reader` = read(real note) vs truth, the floor set by the reader itself."""

    def __init__(self, k_max: int):
        self.k_max = k_max
        self.sums = {}
        self.n = 0

    def _add(self, key, v):
        self.sums[key] = self.sums.get(key, 0) + v.sum(0)

    def add(self, read, real_notes, pred, history, true_pos):
        """real_notes (B, T, D), pred (B, k, D) numpy; true_pos (B, T, 3)."""
        k = self.k_max
        p_pred, y_pred = read(pred)
        p_real, y_real = read(real_notes[:, history : history + k])
        p_last, y_last = read(real_notes[:, history - 1])
        p_last, y_last = p_last[:, None], y_last[:, None]
        truth = true_pos[:, history : history + k]
        cm = lambda a, b: 100 * np.linalg.norm(a - b, axis=-1)  # noqa: E731
        self._add("pos_cm/model", cm(p_pred, truth))
        self._add("pos_cm/copy_last", cm(p_last, truth))
        self._add("pos_cm/reader", cm(p_real, truth))
        self._add("pos_self_cm/model", cm(p_pred, p_real))
        self._add("pos_self_cm/copy_last", cm(p_last, p_real))
        self._add("yaw_self_deg/model", yaw_gap_deg(y_pred, y_real))
        self._add("yaw_self_deg/copy_last", yaw_gap_deg(np.broadcast_to(y_last, y_real.shape), y_real))
        self.n += len(pred)

    def result(self) -> dict:
        return {key: v / self.n for key, v in self.sums.items()} | {"n_clips": self.n}


def measure_state_drift(model, loader, read: StateReader, true_pos: np.ndarray, history: int, k_max: int,
                        img_size: int, device) -> dict:
    """true_pos: (N, T, 3), in the loader's order (shuffle=False)."""
    acc = StateDriftAccumulator(k_max)
    i = 0
    for emb, pred in imagine_batches(model, loader, history, k_max, img_size, device):
        b = len(emb)
        acc.add(read, emb.float().cpu().numpy(), pred.float().cpu().numpy(), history, true_pos[i : i + b])
        i += b
    assert i == len(true_pos), (i, len(true_pos))
    return acc.result()


# ----------------------------------------------------------------------------- probes


def fold(angle, period):
    """Distance to the nearest multiple of `period`, in [0, period/2]."""
    a = np.mod(angle, period)
    return np.minimum(a, period - a)


def probe_targets(obs: np.ndarray, cube_pos: np.ndarray, cube_yaw: np.ndarray) -> dict:
    """The Phase 1 Cube targets (scripts/cube_rotation_check.py), with fair symmetries:
    a two-finger gripper looks the same every 180 deg (x2), a cube every 90 deg (x4)."""
    n = len(obs)
    obs = obs.reshape(n, -1)
    ey = np.arctan2(obs[:, 16], obs[:, 15])  # gripper yaw
    by = cube_yaw.reshape(-1)
    pos = cube_pos.reshape(n, -1)
    return {
        "cube_pos_x": pos[:, 0], "cube_pos_y": pos[:, 1], "cube_pos_z": pos[:, 2],
        "gripper_open": obs[:, 17],
        "gripper_yaw_cos2x": np.cos(2 * ey), "gripper_yaw_sin2x": np.sin(2 * ey),
        "cube_yaw_cos4x": np.cos(4 * by), "cube_yaw_sin4x": np.sin(4 * by),
        "rel_yaw_cos4x": np.cos(4 * (ey - by)), "rel_yaw_sin4x": np.sin(4 * (ey - by)),
    }


ROTATION_TARGETS = ("gripper_yaw_cos2x", "gripper_yaw_sin2x", "cube_yaw_cos4x", "cube_yaw_sin4x",
                    "rel_yaw_cos4x", "rel_yaw_sin4x")


def run_probes(z: np.ndarray, targets: dict, episodes: np.ndarray, readers=("linear", "knn", "trees")) -> dict:
    """R^2 on held-out episodes (80/20 split by episode, random_state 0, as in Phase 1).
    linear: ridge on standardized notes; knn: 10 neighbours on the top 32 principal
    components; trees: boosted trees on the notes."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(z, groups=episodes))
    X = StandardScaler().fit(z[tr]).transform(z)
    P = PCA(min(32, X.shape[1], len(tr)), random_state=0).fit(X[tr]).transform(X) if "knn" in readers else None
    out = {}
    for name, y in targets.items():
        if "linear" in readers:
            out[f"probe/{name}/linear"] = r2_score(y[te], RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[tr], y[tr]).predict(X[te]))
        if "knn" in readers:
            k = min(10, len(tr))
            out[f"probe/{name}/knn"] = r2_score(y[te], KNeighborsRegressor(k, weights="distance").fit(P[tr], y[tr]).predict(P[te]))
        if "trees" in readers:
            m = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(X[tr], y[tr])
            out[f"probe/{name}/trees"] = r2_score(y[te], m.predict(X[te]))
    for reader in readers:
        vals = [out[f"probe/{t}/{reader}"] for t in ROTATION_TARGETS if f"probe/{t}/{reader}" in out]
        if vals:
            out[f"probe/rotation_mean/{reader}"] = float(np.mean(vals))
    return {k: float(v) for k, v in out.items()}


def stream_blocks(streams, dim: int, log=print) -> dict:
    """Index ranges of the note reserved as blocks (I13 streams), read from a run's config.
    Accepted per block: `name: [lo, hi]`, or a mapping with `range: [lo, hi]` or
    `start`/`end` (half-open, negative = from the end, as in Python); a mapping with
    `enabled: false` is skipped. Blocks without an explicit range are reported, not guessed."""
    out = {}
    for name, spec in dict(streams or {}).items():
        rng = spec
        if isinstance(spec, dict):
            if spec.get("enabled", True) is False:
                continue
            rng = spec.get("range", spec.get("dims"))
            if rng is None and "start" in spec and "end" in spec:
                rng = [spec["start"], spec["end"]]
        if not (isinstance(rng, (list, tuple)) and len(rng) == 2):
            log(f"[eval] streams.{name}: no explicit index range in the config, so no block readers for it")
            continue
        lo, hi = (int(v) + dim if int(v) < 0 else int(v) for v in rng)
        if hi == 0 and int(rng[1]) == 0 and int(rng[0]) < 0:  # [-24, 0] = the last 24
            hi = dim
        if not 0 <= lo < hi <= dim:
            raise ValueError(f"streams.{name}: range {list(rng)} is outside a {dim}-number note")
        out[str(name)] = np.arange(lo, hi)
    return out


def block_probes(z: np.ndarray, targets: dict, episodes: np.ndarray, blocks: dict,
                 readers=("linear", "knn", "trees")) -> dict:
    """The probes on each block's dims alone and on the rest of the note, next to the
    whole note (same held-out split as run_probes). Keys probe_block/<part>/<target>/<reader>
    with part = whole, <block>, <block>_rest; plus per reader the means used to compare:
    rotation_mean (as in run_probes), cube_yaw_mean (cos/sin 4x) and cube_pos_mean (x, y, z)."""
    if not blocks:
        return {}
    keep = {k: v for k, v in targets.items() if k in ROTATION_TARGETS or k.startswith("cube_pos_")}
    parts = {"whole": np.arange(z.shape[1])}
    for name, idx in blocks.items():
        parts[name] = idx
        parts[f"{name}_rest"] = np.setdiff1d(np.arange(z.shape[1]), idx)
    out = {}
    for part, idx in parts.items():
        r = run_probes(z[:, idx], keep, episodes, readers)
        for reader in readers:
            for group, names in (("cube_yaw_mean", ("cube_yaw_cos4x", "cube_yaw_sin4x")),
                                 ("cube_pos_mean", ("cube_pos_x", "cube_pos_y", "cube_pos_z"))):
                vals = [r[f"probe/{t}/{reader}"] for t in names if f"probe/{t}/{reader}" in r]
                if vals:
                    r[f"probe/{group}/{reader}"] = float(np.mean(vals))
        out.update({f"probe_block/{part}/" + k[len("probe/"):]: v for k, v in r.items()})
        out[f"probe_block/{part}/dims"] = int(len(idx))
    return out


@torch.no_grad()
def encode_frames_h5(model, h5_path, episodes, stride: int, img_size: int, device, batch: int = 256,
                     columns=("observation", "privileged_block_0_pos", "privileged_block_0_yaw"),
                     distractor=None, fovea=None, pixels=None) -> dict:
    """Notes for every `stride`-th frame of the given episodes, plus true state columns.
    pixels: where the frames come from instead of the h5's compressed "pixels" dataset, anything indexed
    like it (pixels[rows] -> (n, H, W, C) uint8), e.g. a frame_cache.FrameCache holding these rows already
    decoded (the h5 decode is the slow part). Everything else still comes from the h5.
    distractor (distractor.Distractor, from the run's config): paint the same square the run
    trained with, and also return its truth per frame (distractor_xy, distractor_rgb).
    fovea (fovea.Fovea, from the run's config): give the model each frame's fovea centre, from
    the recorded hand position as in training; also returned (fovea_xy)."""
    import h5py
    import hdf5plugin  # noqa: F401

    zs, eps, cols = [], [], {c: [] for c in columns}
    with h5py.File(Path(h5_path).expanduser(), "r") as f:
        lens, offs = f["ep_len"][:], f["ep_offset"][:]
        rows = np.concatenate([offs[e] + np.arange(0, lens[e], stride) for e in episodes])
        eps = np.concatenate([np.full(len(np.arange(0, lens[e], stride)), e) for e in episodes])
        for c in columns:
            cols[c] = f[c][:][rows]  # small columns: read whole, then index
        px = f["pixels"] if pixels is None else pixels
        fxy = None
        if fovea is not None:
            from .data import check_hand_column

            hand = f[fovea.column][:]
            check_hand_column(hand, fovea.column)
            fxy = fovea.xy(hand[rows])
        if distractor is not None:
            # the truth is filled row by row (by mask), so it can only line up with its own frame
            if not (np.diff(rows) > 0).all():
                raise ValueError("encode_frames_h5 needs increasing rows (pass episodes sorted)")
            dxy = np.zeros((len(rows), 2), np.float32)
            drgb = np.zeros((len(rows), 3), np.float32)
        for i in range(0, len(rows), batch):
            r, e_b = rows[i : i + batch], eps[i : i + batch]
            frames = px[r]
            if distractor is not None:
                frames = frames.copy()
                for e in np.unique(e_b):
                    m = e_b == e
                    frames[m], xy, rgb = distractor.apply(frames[m], int(e), r[m] - offs[e])
                    dxy[i : i + batch][m], drgb[i : i + batch][m] = xy, rgb
            x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2)
            x = prepare_pixels(x, img_size)
            info = {"pixels": x[:, None]}
            if fxy is not None:
                info["fovea_xy"] = torch.from_numpy(fxy[i : i + batch]).to(device)[:, None]
            out = model.encode(info)
            zs.append(out["emb"][:, 0].float().cpu())
    if distractor is not None:
        cols.update(distractor_xy=dxy, distractor_rgb=drgb)
    if fxy is not None:
        cols.update(fovea_xy=fxy)
    return {"z": torch.cat(zs).numpy(), "episode": eps, **cols}


def fovea_coverage(fovea, d: dict) -> dict:
    """I07 diagnostic: how often the cube's centre lies inside the fovea crop, over the probe
    frames (when the hand is raised, the crop shows the hand but not the cube below it)."""
    xy = np.asarray(d["fovea_xy"])
    inside = fovea.inside(np.asarray(d["privileged_block_0_pos"]).reshape(len(xy), -1)[:, :3], xy)
    return {"fovea/cube_in_crop_frac": float(inside.mean())}


def note_health(z: np.ndarray) -> dict:
    from .metrics import dead_slots, effective_rank

    t = torch.from_numpy(np.asarray(z))
    d = dead_slots(t)
    return {"health/effective_rank": effective_rank(t), "health/dead_slots": int(d["n_dead"]),
            "health/median_slot_std": float(d["median_std"])}


def note_redundancy(z: np.ndarray, episodes: np.ndarray, cube_pos: np.ndarray, cube_yaw: np.ndarray,
                    ridge: float = 1e-3) -> dict:
    """How much of the note is repeated? (does a redundancy-pruning evo have anything to act on)

    Notes are standardized on the training episodes (80/20 split by episode, random_state 0,
    as for the probes); R^2 is on the held-out 20%. Ridge strength = ridge * n_train on
    standardized slots (mild), the same for every run.
    - slots_r2_gt_0.9 / _0.99: slots predicted from the other d-1 by ridge with held-out R^2 above that
    - pairs_corr_gt_0.9: slot pairs with |correlation| > 0.9
    - pcs_90 / pcs_99: principal components needed for 90% / 99% of the variance
    - loo_*: drop one slot at a time, refit the linear cube position / yaw reader without it;
      a slot is droppable if every target's held-out R^2 changes by < 1% of its full value.
      pos = cube x, y, z; yaw = cos 4θ, sin 4θ."""
    from sklearn.model_selection import GroupShuffleSplit

    z = np.asarray(z, dtype=np.float64)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(z, groups=episodes))
    mu, sd = z[tr].mean(0), z[tr].std(0)
    live = sd > 1e-8 * max(sd.max(), 1e-30)
    Z = (z[:, live] - mu[live]) / sd[live]
    Ztr, Zte = Z[tr], Z[te]
    n, d = Ztr.shape
    lam = ridge * n
    G = Ztr.T @ Ztr
    P = np.linalg.inv(G + lam * np.eye(d))

    def r2(y, yhat):
        ss = ((y - y.mean(0)) ** 2).sum(0)
        return 1 - ((y - yhat) ** 2).sum(0) / np.where(ss > 0, ss, np.nan)

    # each slot from all the others: beta_j = -P[:, j] / P[j, j] (block inverse), own weight 0
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    slot_r2 = r2(Zte, Zte @ B)

    C = np.nan_to_num(np.corrcoef(z[:, live], rowvar=False))
    iu = np.triu_indices(d, 1)
    var = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    cum = np.cumsum(var) / var.sum()

    Y = state_vector(cube_pos, cube_yaw)
    Y = Y - Y[tr].mean(0)
    ZtY = Ztr.T @ Y[tr]
    full = r2(Y[te], Zte @ np.linalg.solve(G + lam * np.eye(d), ZtY))
    drops = np.zeros((d, Y.shape[1]))
    for j in range(d):
        k = np.r_[0:j, j + 1 : d]
        w = np.linalg.solve(G[np.ix_(k, k)] + lam * np.eye(d - 1), ZtY[k])
        drops[j] = full - r2(Y[te], Zte[:, k] @ w)
    rel = np.abs(drops) / np.maximum(np.abs(full), 1e-12)
    pos_ok, yaw_ok = (rel[:, :3] < 0.01).all(1), (rel[:, 3:] < 0.01).all(1)
    key = "health/redundancy/"
    return {
        key + "slots_r2_gt_0.9": int((slot_r2 > 0.9).sum()),
        key + "slots_r2_gt_0.99": int((slot_r2 > 0.99).sum()),
        key + "median_slot_r2": float(np.nanmedian(slot_r2)),
        key + "pairs_corr_gt_0.9": int((np.abs(C[iu]) > 0.9).sum()),
        key + "pcs_90": int(np.searchsorted(cum, 0.90) + 1),
        key + "pcs_99": int(np.searchsorted(cum, 0.99) + 1),
        key + "constant_slots": int((~live).sum()),
        key + "loo_pos_droppable": int(pos_ok.sum()),
        key + "loo_yaw_droppable": int(yaw_ok.sum()),
        key + "loo_both_droppable": int((pos_ok & yaw_ok).sum()),
        key + "loo_pos_max_drop": float(drops[:, :3].max()),
        key + "loo_yaw_max_drop": float(drops[:, 3:].max()),
        key + "reader_pos_r2": float(full[:3].mean()),
        key + "reader_yaw_r2": float(full[3:].mean()),
    }


# ----------------------------------------------------------------------------- run naming


def arm_and_seed(run_name: str) -> tuple[str, int | None]:
    """cube-sigreg-idm-rs-s2 -> ('cube-sigreg-idm-rs', 2)."""
    m = re.match(r"^(.*)-s(\d+)$", run_name)
    return (m.group(1), int(m.group(2))) if m else (run_name, None)
