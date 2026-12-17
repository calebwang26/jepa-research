"""Is a piece of information in the latent? (problem P3, and P4 via subgroups)

Intuition: freeze the model, then fit the simplest possible reader, a
straight-line (linear) map, from the latent to a true quantity (agent x/y,
block angle, the cue colour...). If even a linear reader can recover it on
data it never saw, the information is there in a usable form. If it can't,
the model either threw it away or buried it.

Two things that make probes honest:
1. Split by *episode*, not by frame. Neighbouring frames of one episode are
   nearly identical, so a frame-level split lets the probe "memorize" instead
   of read. Test episodes are never seen during fitting.
2. Report a shuffled-label control. With labels shuffled there is nothing to
   find, so the score must be ~0 (R²) or ~chance (accuracy). If it isn't, the
   probe is cheating somehow.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _split(groups: np.ndarray, test_size: float, seed: int):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(np.zeros(len(groups)), groups=groups))


def linear_probe(
    z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    kind: str = "regression",
    subgroups: np.ndarray | None = None,
    test_size: float = 0.2,
    seed: int = 0,
    shuffle_control: bool = True,
) -> dict:
    """Fit a linear probe z -> y on train episodes, score it on held-out episodes.

    Args:
        z: (N, d) latents.
        y: (N,) or (N, k) targets. Regression scores each column separately.
        groups: (N,) episode id of each row, used for the train/test split.
        kind: "regression" (R², 1 = perfect, 0 = no better than the mean) or
            "classification" (accuracy).
        subgroups: optional (N,) labels. Test score is also reported per label
            (for hidden collapse, P4: fine on average, broken for one subgroup).
        shuffle_control: also fit on shuffled labels, which should score ~0 / chance.
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y)
    groups = np.asarray(groups)
    # Some recorded columns are undefined on some frames (e.g. reward at step 0).
    # Drop those rows rather than guess a value.
    ok = np.isfinite(y.reshape(len(y), -1).astype(np.float64)).all(axis=1)
    n_dropped = int((~ok).sum())
    z, y, groups = z[ok], y[ok], groups[ok]
    if subgroups is not None:
        subgroups = np.asarray(subgroups)[ok]
    tr, te = _split(groups, test_size, seed)

    def fit_score(y_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if kind == "regression":
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
            y2 = y_all.reshape(len(y_all), -1).astype(np.float64)
            model.fit(z[tr], y2[tr])
            return y2[te], model.predict(z[te]).reshape(len(te), -1)
        if kind == "classification":
            model = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=7, max_iter=2000))
            model.fit(z[tr], y_all[tr])
            return y_all[te], model.predict(z[te])
        raise ValueError(f"unknown kind {kind!r}")

    def score(y_true, y_pred) -> list[float] | float:
        if kind == "regression":
            return [float(r2_score(y_true[:, j], y_pred[:, j])) for j in range(y_true.shape[1])]
        return float(accuracy_score(y_true, y_pred))

    y_true, y_pred = fit_score(y)
    out = {"kind": kind, "test": score(y_true, y_pred), "n_train": len(tr), "n_test": len(te), "n_dropped": n_dropped}
    if kind == "classification":
        _, counts = np.unique(y[te], return_counts=True)
        out["chance"] = float(counts.max() / counts.sum())  # always guess the commonest class

    if subgroups is not None:
        sub_te = np.asarray(subgroups)[te]
        out["by_subgroup"] = {
            str(g): score(y_true[sub_te == g], y_pred[sub_te == g]) for g in np.unique(sub_te)
        }

    if shuffle_control:
        rng = np.random.default_rng(seed)
        y_shuf = y[rng.permutation(len(y))]
        out["shuffled_control"] = score(*fit_score(y_shuf))
    return out
