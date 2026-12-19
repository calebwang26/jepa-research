"""I16 precision-weighted planning: turn down the note dimensions the model imagines badly.

The planner (CEM) scores a candidate action sequence by how far the imagined final note is
from the goal note: sum over all 192 dimensions of (imagined - goal)^2, every dimension
counted the same. But the predictor's imagination drifts unevenly: some dimensions are
predicted well five steps ahead, others are close to guesswork. Counting a guessed
dimension as much as a well-predicted one lets CEM chase noise.

The brain's version (predictive coding): each prediction error is weighted by how reliable
that channel is expected to be (its "precision" = 1 / variance). An unreliable channel is
turned down, not switched off.

Two pieces:
1. Fit (scripts/precision_fit.py -> fit_precision): with the encoder and predictor frozen,
   imagine k = 1..H steps ahead on recorded training clips EXACTLY as the planner does
   (LeWM's rollout: start from the planner's 1 real note, window of history_size notes, real
   actions) and compare with the encoder's notes of the real future frames.
     static  per-dimension mean squared error at each k (no training)
     head    a small MLP that predicts per-dimension log-variance, trained with Gaussian
             negative log-likelihood against the real future notes. Its input is the CURRENT
             REAL note and k (input=real, the default) or the IMAGINED note at step k
             (input=pred, candidate-dependent; see "gaming" below).
   basis=pca does the same in the eigenbasis of the rollout errors (a diagonal weighting in
   raw note coordinates ignores that errors in different dimensions are correlated).
2. Planning (install_precision, used by cube_planning.run_planning): replaces the model's
   criterion (the goal cost) on the loaded model instance.
     weighted  cost = sum_d w_d (zhat_d - zgoal_d)^2, w_d proportional to 1/(sigma_d^2 + eps),
               normalised to mean 1 and kept inside [w_min, w_max] (default [0.25, 4]) so no
               dimension is dropped (prior work found Cube's height and gripper information
               in low-variance directions). Uniform sigma gives w = 1: the original cost.
     nll       cost = sum_d (zhat_d - zgoal_d)^2 / sigma_d^2 + sum_d log sigma_d^2
               (+ penalty * sum over steps and dims of log(sigma^2 / reference)), sigma^2 kept
               within [ref / w_max, ref / w_min]. Required for an input=pred head.

Gaming. If sigma depends on the candidate actions and only the weighted distance is used,
CEM is rewarded for picking actions that make the model UNSURE (a large sigma shrinks the
cost). So: weights that do not depend on the candidate (static, or a head that sees only the
current real note) are the default; a candidate-dependent head is only allowed with the full
Gaussian NLL, whose log sigma^2 term charges for that uncertainty.

Thresholds and weights here never receive gradients during planning (it runs under
inference_mode) and the world model itself is never changed.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

EPS = 1e-6
DEFAULT_CLIP = (0.25, 4.0)

# The selection rule (docs/ideas/I16-precision-planning.md, "Protocol"). Fit mode, basis, cost mode
# and penalty are all choices; choosing them by their score on the 200 reported planning rows would
# be tuning on the test set. eval_run.py writes this into metrics.json next to plan/precision/*.
PRECISION_PROTOCOL = ("settings (fit mode, basis, head input, cost mode, penalty) are chosen on a dev split = "
                      "rows 200-599 of a 600-row planning pass (--plan-extra 400, seeding episode) and reported once "
                      "on rows 0-199; rows 0-199 are never used to choose")


# ----------------------------------------------------------------------------- imagination


def planner_rollout(model, emb: torch.Tensor, act_emb: torch.Tensor, context: int, k: int, window: int) -> torch.Tensor:
    """Imagine k notes the way LeWM's rollout (the planner) does: start from the first
    `context` real notes, each new note predicted from the last <= `window` notes (real or
    imagined) and their actions. emb: (B, T, D), act_emb: (B, T, A), T >= context + k.
    Returns (B, k, D): imagined notes for frames context .. context + k - 1. With
    context == window this is evaluation.open_loop. Carries gradients (I23 trains through it)."""
    notes = emb[:, :context]
    out = []
    for i in range(k):
        j = context + i
        lo = max(0, j - window)
        pred = model.predict(notes[:, lo:j], act_emb[:, lo:j])[:, -1:]
        notes = torch.cat([notes, pred], dim=1)
        out.append(pred)
    return torch.cat(out, dim=1)


planner_dream = torch.no_grad()(planner_rollout)  # the same function, without gradients


@torch.no_grad()
def collect(model, loader, context: int, horizon: int, window: int, img_size: int, device, max_batches=None) -> dict:
    """Imagine `horizon` steps on every clip of `loader`. Returns CPU float tensors:
    now (N, D) the last real context note (what the planner sees), pred (N, H, D) imagined
    notes, real (N, H, D) the encoder's notes of the real future frames."""
    from .data import prepare_pixels

    now, pred, real = [], [], []
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        px = batch["pixels"].to(device)
        px = prepare_pixels(px, img_size) if px.dtype == torch.uint8 else px
        act = torch.nan_to_num(batch["action"].to(device).float(), 0.0)  # NaN at episode ends, as in training
        if px.size(1) < context + horizon:
            raise ValueError(f"clips of {px.size(1)} frames; need context + horizon = {context + horizon}")
        info = {"pixels": px, "action": act}
        if "fovea_xy" in batch:  # I07: a fovea run's model needs each frame's crop centre
            info["fovea_xy"] = batch["fovea_xy"].to(device)
        info = model.encode(info)
        emb, act_emb = info["emb"], info["act_emb"]
        p = planner_dream(model, emb, act_emb, context, horizon, window)
        now.append(emb[:, context - 1].float().cpu())
        pred.append(p.float().cpu())
        real.append(emb[:, context:context + horizon].float().cpu())
    if not now:
        raise ValueError("no clips to fit on")
    return {"now": torch.cat(now), "pred": torch.cat(pred), "real": torch.cat(real)}


# ----------------------------------------------------------------------------- the fitted object


def pca_basis(err: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis (D, D), columns = eigenvectors of the errors' second-moment matrix
    E[e e^T], largest first. In this basis the errors are uncorrelated, so a diagonal
    weighting is the full Gaussian one."""
    e = err.double()
    m = e.T @ e / len(e)
    vals, vecs = torch.linalg.eigh(m)
    return vecs[:, torch.argsort(vals, descending=True)].float()


class PrecisionHead(nn.Module):
    """(note, horizon index) -> per-dimension log-variance of the imagination's error."""

    def __init__(self, dim: int, horizon: int, hidden: int = 256):
        super().__init__()
        self.dim, self.horizon, self.hidden = dim, horizon, hidden
        self.net = nn.Sequential(nn.Linear(dim + horizon, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, dim))

    def forward(self, z: torch.Tensor, k: torch.Tensor | int) -> torch.Tensor:
        """z: (..., D); k: 1-based horizon (int or tensor broadcastable to z[..., 0])."""
        k = torch.as_tensor(k, device=z.device).expand(z.shape[:-1])
        onehot = torch.nn.functional.one_hot(k.long() - 1, self.horizon).to(z.dtype)
        return self.net(torch.cat([z, onehot], dim=-1))


class Precision:
    """A fitted precision: per-dimension error variance of the planner's imagination.

    var       (H, D) static mean squared error at k = 1..H (in the chosen basis); always
              present, also the reference that bounds the head's output
    U         (D, D) basis (None = raw note coordinates)
    head      PrecisionHead or None; head_input 'real' (current real note) or 'pred'
    """

    def __init__(self, var, U=None, head=None, head_input="real", settings=None, provenance=None, change=None):
        self.var = torch.as_tensor(var, dtype=torch.float32)
        self.U = None if U is None else torch.as_tensor(U, dtype=torch.float32)
        self.head, self.head_input = head, head_input
        self.settings = dict(settings or {})
        # what it was fitted on (fit episodes + their hash, excluded episodes, checkpoint and recording
        # identity); eval_run.py checks it before planning. None for an object built in code.
        self.provenance = None if provenance is None else dict(provenance)
        # (H, D) mean squared REAL change from the start note at k = 1..H, same basis: 1 - var / change is
        # I22's skill on expert clips (reality_fitness.py). Not used by I16's own weights.
        self.change = None if change is None else torch.as_tensor(change, dtype=torch.float32)

    @property
    def horizon(self) -> int:
        return self.var.shape[0]

    @property
    def mode(self) -> str:
        return "static" if self.head is None else "head"

    @property
    def candidate_dependent(self) -> bool:
        return self.head is not None and self.head_input == "pred"

    def to(self, device):
        self.var = self.var.to(device)
        self.U = None if self.U is None else self.U.to(device)
        if self.head is not None:
            self.head.to(device).eval()
        return self

    def coords(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.U is None else x @ self.U.to(x.dtype)

    def log_var(self, z: torch.Tensor, k: int) -> torch.Tensor:
        """Log-variance (..., D) at horizon k for note(s) z (the current real note for a
        static/real head; the imagined note at step k for a pred head). Static ignores z."""
        if k < 1 or k > self.horizon:
            raise ValueError(f"precision fitted for k = 1..{self.horizon}, asked for k = {k}")
        if self.head is None:
            return torch.log(self.var[k - 1] + EPS).expand(*z.shape[:-1], -1)
        return self.head(z.float(), k).to(z.dtype)

    def save(self, path: Path, extra_json: dict | None = None) -> None:
        """<path> (.pt, what planning loads) and <path>.json (the report). The provenance goes in
        both; the .pt's copy is the one eval_run.py trusts."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = {"var": self.var.cpu(), "U": None if self.U is None else self.U.cpu(), "head_input": self.head_input,
                "settings": self.settings, "head": None, "provenance": self.provenance,
                "change": None if self.change is None else self.change.cpu()}
        if self.head is not None:
            blob["head"] = {"state": self.head.state_dict(), "dim": self.head.dim, "horizon": self.head.horizon,
                            "hidden": self.head.hidden}
        torch.save(blob, path)
        info = {"mode": self.mode, "basis": "raw" if self.U is None else "pca", "head_input": self.head_input,
                **self.settings, **(self.provenance or {}), "var_per_dim": self.var.cpu().tolist(), **(extra_json or {})}
        path.with_suffix(".json").write_text(json.dumps(info, indent=2))

    @classmethod
    def load(cls, path) -> "Precision":
        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        head = None
        if blob.get("head"):
            h = blob["head"]
            head = PrecisionHead(h["dim"], h["horizon"], h["hidden"])
            head.load_state_dict(h["state"])
            head.eval()
        return cls(blob["var"], blob.get("U"), head, blob.get("head_input", "real"), blob.get("settings"),
                   blob.get("provenance"), blob.get("change"))


# ----------------------------------------------------------------------------- weights and costs


def normalised_weights(sigma2: torch.Tensor, clip=DEFAULT_CLIP, eps: float = EPS, iters: int = 60) -> torch.Tensor:
    """w_d = clip(c / (sigma_d^2 + eps), w_min, w_max) over the last axis, with c chosen so
    mean_d w_d = 1 exactly (bisection on c; the mean is monotone in c). Equal sigma -> all 1
    (exactly), so the cost is the original one. clip=None: plain normalisation."""
    p = 1.0 / (sigma2.double() + eps)
    if bool((p == p[..., :1]).all()):
        return torch.ones_like(sigma2)
    w = p / p.mean(-1, keepdim=True)
    if clip is None:
        return w.to(sigma2.dtype)
    lo, hi = clip
    if not lo <= 1.0 <= hi:
        raise ValueError(f"weight bounds {clip} must contain 1 (the mean)")
    a = torch.full_like(w[..., :1], 1e-12)  # scale factors on w: mean(clip(a*w)) <= 1 <= mean(clip(b*w))
    b = torch.full_like(w[..., :1], 1e12)
    for _ in range(iters * 2):
        mid = (a * b).sqrt()
        too_big = (mid * w).clamp(lo, hi).mean(-1, keepdim=True) > 1.0
        b = torch.where(too_big, mid, b)
        a = torch.where(too_big, a, mid)
    c = (a * b).sqrt()
    return (c * w).clamp(lo, hi).to(sigma2.dtype)


def lewm_cost(pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
    """LeWM's criterion (third_party/le-wm/jepa.py JEPA.criterion), for reference and tests."""
    goal = goal_emb[..., -1:, :].expand_as(pred_emb)
    return torch.nn.functional.mse_loss(pred_emb[..., -1:, :], goal[..., -1:, :].detach(), reduction="none").sum(
        dim=tuple(range(2, pred_emb.ndim)))


def precision_cost(prec: Precision, info_dict: dict, mode: str = "weighted", penalty: float = 0.0,
                   clip=DEFAULT_CLIP) -> torch.Tensor:
    """The goal cost (B, S) with precision. info_dict as LeWM's criterion receives it:
    predicted_emb (B, S, context + k, D), goal_emb (B, S, T, D), emb (B, S, context, D) the
    real context notes (the planner's current observation)."""
    pred, goal, ctx = info_dict["predicted_emb"], info_dict["goal_emb"], info_dict["emb"]
    context = ctx.shape[-2]
    k = pred.shape[-2] - context
    fitted = prec.settings.get("context")
    if fitted is not None and int(fitted) != context:
        raise ValueError(f"precision fitted from {fitted} real note(s) but the planner starts from {context}; refit "
                         f"with --context {context}")
    diff = prec.coords(pred[..., -1, :] - goal[..., -1, :].detach())  # (B, S, D)
    if mode == "weighted":
        if prec.candidate_dependent:
            raise ValueError("a head that reads the imagined note (input=pred) lets CEM pick actions that make the "
                             "model unsure; use precision_mode='nll'")
        if penalty:
            raise ValueError("precision_penalty needs candidate-dependent sigma (an input=pred head, mode nll); "
                             "with these weights it would add the same constant to every candidate")
        if prec.head is None:  # static: one weight vector per k, the same for every env and candidate
            w = normalised_weights(prec.var[k - 1] + EPS, clip).to(diff.dtype)
        else:
            w = normalised_weights(prec.log_var(ctx[..., -1, :], k).exp(), clip)
        return (w * diff.pow(2)).sum(-1)
    if mode != "nll":
        raise ValueError(f"precision_mode must be weighted or nll, got {mode}")
    lo, hi = clip if clip is not None else (0.0, float("inf"))

    def bounded_log_var(z, step):
        ref = torch.log(prec.var[step - 1] + EPS).to(z.dtype)
        lv = prec.log_var(z, step)
        lo_lv = ref - float(np.log(hi)) if hi != float("inf") else torch.full_like(ref, -float("inf"))
        hi_lv = ref - float(np.log(lo)) if lo > 0 else torch.full_like(ref, float("inf"))
        return torch.maximum(torch.minimum(lv, hi_lv), lo_lv), ref

    z_k = pred[..., -1, :] if prec.candidate_dependent else ctx[..., -1, :]
    lv, _ = bounded_log_var(z_k, k)
    cost = (diff.pow(2) * torch.exp(-lv)).sum(-1) + lv.sum(-1)
    if penalty:
        if not prec.candidate_dependent:
            raise ValueError("precision_penalty needs an input=pred head (otherwise it is the same for every candidate)")
        for step in range(1, k + 1):
            lvs, ref = bounded_log_var(pred[..., context + step - 1, :], step)
            cost = cost + penalty * (lvs - ref).sum(-1)
    return cost


def install_precision(model, prec: Precision | None, mode: str = "weighted", penalty: float = 0.0, clip=DEFAULT_CLIP):
    """Replace the goal cost of THIS model instance (LeWM's get_cost calls self.criterion,
    which the CEM solver calls for every batch of candidates). prec None: nothing changes.
    Returns the model."""
    if prec is None:
        return model
    if mode not in ("weighted", "nll"):
        raise ValueError(f"precision_mode must be weighted or nll, got {mode}")
    if mode == "weighted" and (prec.candidate_dependent or penalty):
        raise ValueError("weighted mode needs candidate-independent weights and no penalty; use mode nll")
    device = next(model.parameters()).device
    prec.to(device)

    def criterion(self, info_dict: dict):
        return precision_cost(prec, info_dict, mode, penalty, clip)

    model.criterion = types.MethodType(criterion, model)
    model._precision = {"mode": mode, "penalty": penalty, "clip": clip, **prec.settings}
    return model


# ----------------------------------------------------------------------------- fitting


def fit_static(data: dict, basis: str = "raw") -> Precision:
    err = data["pred"] - data["real"]  # (N, H, D)
    U = pca_basis(err[:, -1]) if basis == "pca" else None
    moved = data["real"] - data["now"][:, None]
    e, c = (err, moved) if U is None else (err @ U, moved @ U)
    return Precision(e.pow(2).mean(0), U, change=c.pow(2).mean(0))


def fit_head(data: dict, basis: str = "raw", head_input: str = "real", steps: int = 2000, batch: int = 512,
             lr: float = 1e-3, hidden: int = 256, seed: int = 0, log=print) -> tuple[Precision, list]:
    """Train a PrecisionHead with Gaussian NLL, 0.5 * (log s^2 + e^2 / s^2), on every (clip, k)."""
    static = fit_static(data, basis)
    err = data["pred"] - data["real"]
    e = err if static.U is None else err @ static.U
    N, H, D = e.shape
    torch.manual_seed(seed)
    head = PrecisionHead(D, H, hidden)
    with torch.no_grad():  # start at the static answer (mean over k), so the head only learns the remainder
        head.net[-1].weight.mul_(0.01)
        head.net[-1].bias.copy_(torch.log(static.var.mean(0) + EPS))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for step in range(steps):
        i = torch.randint(0, N, (batch,), generator=g)
        k = torch.randint(1, H + 1, (batch,), generator=g)
        z = data["now"][i] if head_input == "real" else data["pred"][i, k - 1]
        lv = head(z, k)
        target = e[i, k - 1]
        loss = 0.5 * (lv + target.pow(2) * torch.exp(-lv)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if log and (step % max(1, steps // 10) == 0 or step == steps - 1):
            log(f"  head step {step}: NLL {loss.item():.4f}")
    head.eval()
    return Precision(static.var, static.U, head, head_input, change=static.change), losses


@torch.no_grad()
def calibration(prec: Precision, data: dict) -> dict:
    """Per horizon k, on the given clips: the predicted squared error (sum over dims of sigma^2)
    vs the actual one, their ratio (1 = calibrated), the mean of e^2 / sigma^2 (1 =
    calibrated per dim), the Gaussian NLL per dim, and the rank correlation over dims
    between predicted and actual error (does it know WHICH dims are bad?)."""
    err = prec.coords(data["pred"] - data["real"])
    out = {}
    for k in range(1, prec.horizon + 1):
        z = data["pred"][:, k - 1] if prec.candidate_dependent else data["now"]
        lv = prec.log_var(z, k).float()
        s2, e2 = lv.exp(), err[:, k - 1].pow(2)
        pd, ad = s2.mean(0).numpy(), e2.mean(0).numpy()
        rank = lambda x: np.argsort(np.argsort(x))  # noqa: E731
        out[f"k{k}"] = {
            "pred_sq_err": float(s2.sum(-1).mean()), "actual_sq_err": float(e2.sum(-1).mean()),
            "ratio_pred_over_actual": float(s2.sum(-1).mean() / e2.sum(-1).mean().clamp_min(1e-12)),
            "mean_z2": float((e2 / s2).mean()), "nll_per_dim": float(0.5 * (lv + e2 / s2).mean()),
            "dim_rank_corr": float(np.corrcoef(rank(pd), rank(ad))[0, 1]),
        }
    return out


# ----------------------------------------------------------------------------- the whole fit on a finished run

PLANNER_CONTEXT = 1  # stable_worldmodel PlanConfig.history_len default; LeWM's cube.yaml does not set it
PLANNER_WINDOW = 3   # LeWM's get_cost calls rollout() with its default history_size=3


def precision_name(mode: str, basis: str = "raw", head_input: str = "real") -> str:
    return mode + ("-pca" if basis == "pca" else "") + ("-pred" if mode == "head" and head_input == "pred" else "")


def loader_episodes(loader) -> np.ndarray:
    """Episode ids of the clips a loader reads (a Subset of a dataset with clip_indices)."""
    sub = loader.dataset
    ci = np.asarray(sub.dataset.clip_indices)[np.asarray(sub.indices)]
    return np.unique(ci[:, 0])


def episode_hash(episodes) -> str:
    import hashlib

    return hashlib.sha256(",".join(str(int(e)) for e in sorted(episodes)).encode()).hexdigest()[:16]


def file_sha256(path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_identity(ckpt, epoch=None, step=None) -> dict:
    """Which weights file a precision was fitted on. Matched at eval by size + sha256 of the file
    (path and mtime are recorded but not compared: the run folder may be copied to the eval box)."""
    p = Path(ckpt).expanduser().resolve()
    st = p.stat()
    return {"path": str(p), "name": p.name, "run": p.parent.parent.name, "epoch": epoch, "step": step,
            "size": int(st.st_size), "mtime": float(st.st_mtime), "sha256": file_sha256(p)}


def recording_identity(h5, n_sample: int = 4096) -> dict:
    """Which recording the episode ids refer to: its episode index (ep_len, ep_offset) plus the
    action column at up to n_sample evenly spaced rows, hashed. Cheap (no pixels read). Matched at
    eval by file size + this hash (path and mtime recorded, not compared)."""
    import hashlib

    import h5py
    import hdf5plugin  # noqa: F401

    p = Path(str(h5)).expanduser().resolve()
    st = p.stat()
    h = hashlib.sha256()
    with h5py.File(p, "r") as f:
        lens, offs = np.asarray(f["ep_len"][:], np.int64), np.asarray(f["ep_offset"][:], np.int64)
        h.update(lens.tobytes())
        h.update(offs.tobytes())
        if "action" in f and len(f["action"]):
            rows = np.unique(np.linspace(0, len(f["action"]) - 1, min(n_sample, len(f["action"]))).astype(np.int64))
            h.update(np.ascontiguousarray(f["action"][rows], dtype=np.float32).tobytes())
    return {"path": str(p), "size": int(st.st_size), "mtime": float(st.st_mtime), "n_episodes": int(len(lens)),
            "index_sha256": h.hexdigest()}


def same_checkpoint(fitted: dict | None, current: dict) -> str | None:
    """None if `fitted` (from the precision file) and `current` are the same weights file, else why not."""
    if not fitted:
        return "the precision file does not record which checkpoint it was fitted on"
    for k in ("size", "sha256"):
        if fitted.get(k) != current.get(k):
            return (f"it was fitted on {fitted.get('path')} (run {fitted.get('run')}, epoch {fitted.get('epoch')}), "
                    f"but this eval scores {current.get('path')} (epoch {current.get('epoch')}): the weights differ ({k})")
    return None


def same_recording(fitted: dict | None, current: dict) -> str | None:
    """None if `fitted` and `current` are the same recording, else why not."""
    if not fitted:
        return "the precision file does not record which recording its episode ids come from"
    for k in ("size", "index_sha256"):
        if fitted.get(k) != current.get(k):
            return (f"its episode ids come from {fitted.get('path')}, but this eval reads {current.get('path')}: a "
                    f"different recording ({k} differs)")
    return None


def fit_data(cfg, context: int, horizon: int, plan_episodes: int = 200, plan_seed: int = 42, plan_extra: int = 0):
    """Training and held-out clips of history_size + num_preds >= context + horizon frames.

    No leakage: nothing the precision is fitted on is ever scored.
      - held-out: exactly the episodes scripts/eval_run.py holds out (evaluation.val_episodes on
        the run's ordinary clips, same data_seed); used only to report calibration.
      - planning: the episodes of the planner's start states (cube_planning.planning_episodes,
        the same sampling as run_planning, for plan_episodes / plan_seed) are dropped whole.
      - fit: the remaining (training) episodes.
    Returns (data, fit_episodes, held_out_episodes, planning_episodes); raises on any overlap."""
    from omegaconf import OmegaConf

    from .cube_planning import planning_episodes
    from .data import Data, build_data, load_dataset
    from .evaluation import val_episodes

    held_out = val_episodes(load_dataset(cfg), cfg)
    plan_eps = planning_episodes(Path(str(cfg.data.dataset.name)).expanduser(), plan_episodes, plan_seed, extra=plan_extra)
    dcfg = cfg.copy()
    dcfg.num_preds = max(1, context + horizon - int(cfg.history_size))
    for block in ("streams.prog", "surprise"):  # plain clips: no later frame, no clip weights
        if OmegaConf.select(dcfg, f"{block}.enabled"):
            OmegaConf.update(dcfg, f"{block}.enabled", False)
    data = build_data(dcfg, load_dataset(dcfg), val_episodes=np.union1d(held_out, plan_eps))
    # calibration on the held-out episodes only (build_data's val side also holds the planning ones)
    vsub = data.val.dataset
    ci = np.asarray(vsub.dataset.clip_indices)
    keep = [i for i in vsub.indices if int(ci[i, 0]) in set(held_out.tolist())]
    val = torch.utils.data.DataLoader(torch.utils.data.Subset(vsub.dataset, keep), batch_size=data.val.batch_size,
                                      shuffle=False, num_workers=data.val.num_workers)
    data = Data(data.train, val, data.action_dim, data.n_train_episodes, len(held_out))
    fit_eps, val_eps = loader_episodes(data.train), loader_episodes(data.val)
    if np.intersect1d(fit_eps, np.union1d(held_out, plan_eps)).size:
        raise RuntimeError("precision fit clips include held-out or planning (scored) episodes")
    if not set(val_eps.tolist()) <= set(held_out.tolist()):
        raise RuntimeError("calibration clips outside the held-out episodes")
    return data, fit_eps, held_out, plan_eps


def check_no_leak(info: dict, scored_episodes, what: str = "this eval") -> None:
    """Raise if a fitted precision (its provenance or .json, `info`) was fitted on any episode in
    scored_episodes, does not list its fit episodes (then it cannot be checked), lists none, or its
    list does not match the hash recorded at fit time."""
    fit = info.get("train_episodes")
    if fit is None:
        raise RuntimeError("the precision file lists no fit episodes, so leakage cannot be ruled out: refit it with "
                           "scripts/precision_fit.py")
    if len(fit) == 0:
        raise RuntimeError("the precision file lists an empty set of fit episodes: nothing can have been fitted on "
                           "that; refit it with scripts/precision_fit.py")
    want = info.get("train_episodes_sha256")
    if want is None:
        raise RuntimeError("the precision file has no hash of its fit episodes: refit it with scripts/precision_fit.py")
    if episode_hash(fit) != want:
        raise RuntimeError("the precision file's fit-episode list does not match the hash recorded when it was "
                           "fitted (edited or mixed up): refit it")
    leak = set(int(e) for e in fit) & set(int(e) for e in scored_episodes)
    if leak:
        raise RuntimeError(f"precision leak: it was fitted on {len(leak)} episodes that {what} scores (e.g. "
                           f"{sorted(leak)[:5]}); refit with the same --plan-episodes/--plan-seed as the eval")


def check_provenance(prov: dict | None, scored_episodes, checkpoint: dict, recording: dict,
                     what: str = "this eval") -> None:
    """Everything eval_run.py checks before planning with a precision file: it was fitted on THIS
    checkpoint, its episode ids come from THIS recording, and none of its (non-empty, hash-checked)
    fit episodes is scored. Raises RuntimeError with the reason."""
    if not prov:
        raise RuntimeError("the precision file records no provenance (fit episodes, checkpoint, recording): refit "
                           "it with scripts/precision_fit.py")
    for why in (same_checkpoint(prov.get("checkpoint_identity"), checkpoint),
                same_recording(prov.get("recording"), recording)):
        if why:
            raise RuntimeError(f"precision file mismatch: {why}; refit it on this run's checkpoint and recording")
    check_no_leak(prov, scored_episodes, what)


def fit_precision(run, mode: str = "static", horizon: int = 5, basis: str = "raw", head_input: str = "real",
                  context: int = PLANNER_CONTEXT, window: int = PLANNER_WINDOW, max_clips: int = 20000,
                  val_clips: int = 4096, steps: int = 2000, device=None, data=None, out=None, log=print,
                  plan_episodes: int = 200, plan_seed: int = 42, plan_extra: int = 0) -> Path:
    """Fit on a finished run and save <run>/precision/<name>.pt + .json. data: a Data with
    .train/.val loaders (tests); default: the run's own recording."""
    from omegaconf import OmegaConf

    from .evaluation import load_model, pick_checkpoint
    from .train import BASE_CONFIG

    log = log or (lambda s: None)
    if mode not in ("static", "head"):
        raise ValueError(f"mode must be static or head, got {mode}")
    if basis not in ("raw", "pca") or head_input not in ("real", "pred"):
        raise ValueError("basis must be raw|pca, head_input real|pred")
    if mode == "static" and head_input == "pred":
        raise ValueError("head_input=pred needs mode=head (static weights read no note)")
    if not (1 <= context and 1 <= window and 1 <= horizon):
        raise ValueError("context, window and horizon must be >= 1")
    run = Path(run)
    cfg = OmegaConf.merge(OmegaConf.load(BASE_CONFIG), OmegaConf.load(run / "config.yaml"))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = pick_checkpoint(run)
    model, minfo = load_model(ckpt, device)
    # which weights this precision belongs to: eval_run.py refuses it for any other checkpoint
    prov = {"checkpoint_identity": checkpoint_identity(ckpt, minfo.get("epoch"), minfo.get("step"))}
    if data is None:
        if cfg.get("surprise"):
            cfg.surprise.enabled = False  # as scripts/eval_run.py: clip weights only matter for training
        data, train_eps, held_out, plan_eps = fit_data(cfg, context, horizon, plan_episodes, plan_seed, plan_extra)
        if len(train_eps) == 0:
            raise RuntimeError("no training episodes left to fit on after keeping out the held-out and planning ones")
        prov.update({"train_episodes": [int(e) for e in train_eps], "train_episodes_sha256": episode_hash(train_eps),
                     "heldout_episodes": [int(e) for e in held_out],
                     "excluded_planning": {"plan_episodes": plan_episodes, "plan_seed": plan_seed, "plan_extra": plan_extra,
                                           "episodes": [int(e) for e in plan_eps], "sha256": episode_hash(plan_eps)},
                     # the episode ids above are rows of THIS recording's ep_len/ep_offset
                     "recording": recording_identity(cfg.data.dataset.name)})
        log(f"[precision] fitting on {len(train_eps)} training episodes ({len(held_out)} held out for calibration, "
            f"{len(plan_eps)} planning-start episodes (seed {plan_seed}, {plan_episodes} starts) kept out)")
    bs = data.train.batch_size or 1
    log(f"[precision] imagining k=1..{horizon} from {context} real note(s), window {window}: up to {max_clips} "
        f"training clips, {val_clips} held-out")
    train = collect(model, data.train, context, horizon, window, cfg.img_size, device, -(-max_clips // bs))
    val = collect(model, data.val, context, horizon, window, cfg.img_size, device, -(-val_clips // bs))
    extra = {}
    if mode == "static":
        prec = fit_static(train, basis)
    else:
        prec, losses = fit_head(train, basis, head_input, steps=steps, log=log)
        extra["head_nll_first_last"] = [losses[0], losses[-1]]
        extra["static_calibration_val"] = calibration(fit_static(train, basis), val)
    prec.settings = {"run": str(run.resolve()), "checkpoint": ckpt.name, "horizon": horizon, "context": context,
                     "window": window, "train_clips": len(train["now"]), "val_clips": len(val["now"]),
                     **({"head_steps": steps} if mode == "head" else {})}
    prec.provenance = prov
    extra["calibration_train"] = calibration(prec, train)
    extra["calibration_val"] = calibration(prec, val)
    # how uneven the imagination is at the planning horizon, and what the weights look like
    w = normalised_weights(prec.var[-1][None])[0]
    extra["planning_horizon_weights"] = {"min": float(w.min()), "max": float(w.max()),
                                        "at_floor": int((w <= DEFAULT_CLIP[0] + 1e-9).sum()),
                                        "at_cap": int((w >= DEFAULT_CLIP[1] - 1e-9).sum()),
                                        "var_max_over_min": float(prec.var[-1].max() / prec.var[-1].min().clamp_min(1e-12))}
    path = Path(out) if out else run / "precision" / f"{precision_name(mode, basis, head_input)}.pt"
    prec.save(path, extra)
    c = extra["calibration_val"][f"k{horizon}"]
    log(f"[precision] wrote {path}: held-out k={horizon} predicted/actual squared error "
        f"{c['ratio_pred_over_actual']:.2f}, mean e^2/s^2 {c['mean_z2']:.2f}, dim rank corr {c['dim_rank_corr']:.2f}; "
        f"weights {w.min():.2f}..{w.max():.2f}")
    return path
