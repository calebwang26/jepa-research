"""I23 practice: the plans a model made, and what really happened when they were run, as training
data for its predictor (used by `python -m jepa_research.sleep <run> sleep.mode=practice`).

Intuition: the expert recording almost never shows a closed gripper away from the cube, so the
predictor guesses there, and the planner picks exactly the plans whose guess is too good. Here the
predictor is shown its own plans again, next to what the camera saw.

A practice plan comes from a record file of the model's planning (reality_fitness.PlanRecorder):
  z0       the real note the plan started from
  actions  the plan's normalised actions, one row per 5-step block, as the model receives them
  z        the real notes at blocks 1..H while the plan ran
The simulator facts in the file (label_*) are never read. The imagined notes (zhat) are used once,
before training, to check that this code imagines what the planner imagined.

Held out by EPISODE: whether an episode is held out depends only on its id and the seed, so it stays
held out in later rounds (the round-2 model inherits the round-1 model's weights).

Eval side (practice_rows, practised_episodes, refuse_practised): which rows a model practises on, and the
check that keeps them out of its scores. See docs/worker-briefs/practice-retraining.md. Contract between
the two sides: the practice run's config.yaml lists every episode the model has practised on, its source
runs' included, as `sleep.practice.episodes` (the records' meta["train_episodes"]). A run that practised
without that list is refused: nobody could tell which episodes it has seen.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .precision import PLANNER_CONTEXT, PLANNER_WINDOW, file_sha256, planner_rollout
from .proposal import check_fingerprint
from .reality_fitness import load_record

_TAG = 0x23  # keeps these draws apart from any other generator seeded with the same seed
NEEDS = ("z0", "z", "zhat", "actions", "episode")
PROTOCOL = (200, 400)  # the 600 protocol rows: 200 test + 400 dev (run_planning's num_eval and extra_eval)
MAX_ROUNDS = 5  # the eligible episodes are dealt out to this many rounds


def held_out(episodes, frac: float, seed: int) -> np.ndarray:
    """Bool per entry: is this episode held out? A pure function of (seed, episode id)."""
    ids, inv = np.unique(np.asarray(episodes, dtype=np.int64), return_inverse=True)
    u = np.array([np.random.default_rng([int(seed), _TAG, int(e)]).random() for e in ids])
    return (u < frac)[inv]


def read_record(path, model=None) -> tuple[dict, dict]:
    """load_record (never the labels), refusing what practice cannot use: a record before format 2
    (no actions), and one whose notes come from another encoder than `model`'s."""
    rec, meta = load_record(path)
    if meta.get("format", 1) < 2:
        raise ValueError(f"{path}: record format {meta.get('format', 1)} has no actions; practice needs format 2")
    if lost := [k for k in NEEDS if k not in rec]:
        raise ValueError(f"{path}: the record lacks {', '.join(lost)}")
    if not all(np.isfinite(rec[k]).all() for k in ("z0", "z", "actions")):
        raise ValueError(f"{path}: the record holds NaN or infinite values")
    if model is not None:
        if "encoder_fingerprint" not in meta or "img_size" not in meta:
            raise ValueError(f"{path}: the record has no encoder fingerprint, so its notes cannot be matched to this model")
        try:
            check_fingerprint(meta, model)
        except ValueError as e:
            raise ValueError(f"{path}: recorded with another encoder than this run's (fingerprint differs)") from e
    return rec, meta


class Practice:
    """The plans of one or more records, split into training and held-out episodes."""

    def __init__(self, paths, model, horizon: int, val_frac: float, seed: int, device="cpu"):
        if not 0 < val_frac < 1:
            raise ValueError(f"sleep.practice.val_frac must be between 0 and 1, got {val_frac}")
        recs, self.files, self.given = [], [], set()  # given: every episode of the records
        for p in paths:
            rec, meta = read_record(p, model)
            if rec["z"].shape[1] != horizon:
                raise ValueError(f"{p}: plans of {rec['z'].shape[1]} blocks, but sleep.k = {horizon}")
            recs.append(rec)
            self.given |= {int(e) for e in (*rec["episode"], *meta.get("train_episodes", ()))}
            self.files.append({"path": str(p), "sha256": file_sha256(p), "plans": len(rec["z0"]),
                               "checkpoint_sha256": (meta.get("checkpoint_identity") or {}).get("sha256")})
        if len({f["sha256"] for f in self.files}) < len(self.files):
            raise ValueError("the same record is listed twice")
        cat = lambda k: np.concatenate([r[k] for r in recs])  # noqa: E731
        t = lambda k: torch.from_numpy(cat(k)).float().to(device)  # noqa: E731
        self.z0, self.z, self.zhat, self.actions = t("z0"), t("z"), t("zhat"), t("actions")
        self.file = np.repeat(np.arange(len(recs)), [len(r["z0"]) for r in recs])
        self.episode, self.seed, self.horizon = cat("episode").astype(np.int64), int(seed), int(horizon)
        val = held_out(self.episode, val_frac, seed)
        self.train, self.val = np.flatnonzero(~val), np.flatnonzero(val)
        if not len(self.train) or not len(self.val):
            raise ValueError(f"{len(np.unique(self.episode))} practice episodes are too few to hold out {val_frac:.0%}")

    def draw(self, n: int, step: int, seed: int) -> np.ndarray:
        """n training plans for this step: a pure function of (seed, step), so a resumed run sees the
        same plans and no other randomness moves."""
        g = np.random.default_rng([int(seed), _TAG, 1, int(step)])
        return g.choice(self.train, size=n, replace=n > len(self.train))

    def imagine(self, model, idx) -> torch.Tensor:
        """The plans' imagined notes (n, H, D), by the planner's own rule, with gradients."""
        act_emb = model.action_encoder(self.actions[idx])
        return planner_rollout(model, self.z0[idx][:, None], act_emb, context=PLANNER_CONTEXT, k=self.horizon,
                               window=PLANNER_WINDOW)

    @torch.no_grad()
    def imagine_all(self, model, idx, batch: int = 512) -> torch.Tensor:
        return torch.cat([self.imagine(model, idx[i:i + batch]) for i in range(0, len(idx), batch)]).float()

    def skill(self, model, idx) -> list[float]:
        """Per block: 1 - (squared dream error) / (squared real change since z0), pooled over plans and
        dims, as reality_fitness's pooled skill. 1 = exact, 0 = no better than 'nothing changes'."""
        err = (self.imagine_all(model, idx) - self.z[idx]).double().pow(2).sum((0, 2))
        change = (self.z[idx] - self.z0[idx][:, None]).double().pow(2).sum((0, 2))
        return (1 - err / change.clamp_min(1e-12)).tolist()

    def error(self, model, idx) -> float:
        """Mean squared dream error over plans, blocks and dims: the training loss, on these plans."""
        return float((self.imagine_all(model, idx) - self.z[idx]).double().pow(2).mean())

    def check_reproduces(self, model, weights_sha256: str, tol: float = 1e-2) -> int:
        """Before training: for the records made with exactly these weights, this code must imagine what
        the planner imagined. Returns how many plans were checked (0 = no such record)."""
        mine = [i for i, f in enumerate(self.files) if f["checkpoint_sha256"] == weights_sha256]
        idx = np.flatnonzero(np.isin(self.file, mine))
        if len(idx):
            want = self.zhat[idx]
            off = ((self.imagine_all(model, idx) - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-6)).max()
            if not off <= tol:
                raise RuntimeError(f"replaying the recorded plans does not give the recorded dreams (off by {float(off):.1%}): "
                                   "the record and this code disagree about the actions or the rollout")
        return len(idx)

    def summary(self, trained: bool) -> dict:
        """What this run practised on, for practice.json. trained=False: the control, which is only
        scored on these plans."""
        ids = lambda i: sorted(set(self.episode[i].tolist()))  # noqa: E731
        return {"records": self.files, "trained_on_them": trained, "train_plans": len(self.train), "val_plans": len(self.val),
                "train_episodes": ids(self.train), "val_episodes": ids(self.val)}


# ----------------------------------------------------------------------------- eval side: practice rows


def practice_rows(h5, round_: int, n: int, seed: int = 42, held_out=()) -> tuple[np.ndarray, np.ndarray]:
    """(rows, episode of each) for practice round round_ (1..MAX_ROUNDS): n different episodes, one start row in each,
    drawn from the rows the protocol could draw. Never an episode that holds one of the 600 protocol rows, nor one in
    held_out (the trainer's validation episodes: the drift and the probes are scored on them).

    One fixed shuffle of the eligible episodes is dealt out to the rounds, so rounds share no episode whatever their n.
    The start row comes from the round's own generator."""
    from .cube_planning import episode_and_step, start_rows, valid_start_rows

    if not 1 <= round_ <= MAX_ROUNDS:
        raise ValueError(f"practice round must be 1..{MAX_ROUNDS}, got {round_}")
    ep, step = episode_and_step(h5)
    valid = valid_start_rows(ep, step)
    protocol = ep[start_rows(ep, step, PROTOCOL[0], seed, extra=PROTOCOL[1])]
    pool = np.setdiff1d(ep[valid], np.union1d(protocol, np.asarray(held_out, dtype=np.int64)))
    mine = np.random.default_rng([int(seed), 23]).permutation(pool)[round_ - 1::MAX_ROUNDS]
    if not 0 < n <= len(mine):
        raise ValueError(f"practice round {round_} has {len(mine)} episodes, {n} asked")
    rows = valid[np.isin(ep[valid], mine[:n])]
    rows = np.random.default_rng([int(seed), 23, int(round_)]).permutation(rows)
    _, first = np.unique(ep[rows], return_index=True)  # one random row per episode
    rows = np.sort(rows[first])
    return rows, ep[rows]


def practised_episodes(run) -> np.ndarray:
    """The episodes the model in this run folder practised on in the simulator (none for an ordinary run)."""
    from omegaconf import OmegaConf

    path = Path(run) / "config.yaml"
    if not path.exists():
        return np.zeros(0, np.int64)
    p = OmegaConf.select(OmegaConf.load(path), "sleep.practice")
    if p is None:
        return np.zeros(0, np.int64)
    eps = p.get("episodes")
    if p.get("records") and float(p.get("share", 0)) > 0 and not eps:
        raise ValueError(f"{path}: practised on records but sleep.practice.episodes does not say on which episodes")
    return np.unique(np.asarray(list(eps or []), dtype=np.int64))


def refuse_practised(run, episodes, what: str) -> None:
    """Raise if this model practised on an episode it is about to be scored on."""
    both = np.intersect1d(practised_episodes(run), np.asarray(episodes))
    if len(both):
        raise ValueError(f"{Path(run).name} practised on {len(both)} of the episodes {what} uses (e.g. "
                         f"{both[:5].tolist()}): that score would be on training data")
