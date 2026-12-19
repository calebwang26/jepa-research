"""I23 practice retraining, eval side: which rows a model practises on, and the check that keeps them out of its scores.
See docs/worker-briefs/practice-retraining.md.

Contract with the training side (sleep.mode=practice): the practice run's config.yaml lists every episode the model has
practised on, its source runs' included, as `sleep.practice.episodes` (the records' meta["train_episodes"]). A run that
practised without that list is refused: nobody could tell which episodes it has seen."""

from __future__ import annotations

from pathlib import Path

import numpy as np

PROTOCOL = (200, 400)  # the 600 protocol rows: 200 test + 400 dev (run_planning's num_eval and extra_eval)
MAX_ROUNDS = 5  # the eligible episodes are dealt out to this many rounds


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
