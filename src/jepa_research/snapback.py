"""I14 snap-back: clean up every imagined note of a FROZEN world model (docs/ideas/I14-snap-back.md).

Why: when the planner imagines k steps ahead it feeds the predictor its own guesses. Each guess
is a little off, and the next guess starts from that slightly-wrong note, so the errors add up
("dream drift"). The brain has a known trick against this kind of drift: attractor networks
(hippocampal CA3, head-direction cells) pull a noisy internal state back to the nearest pattern
they have actually experienced. Here, after every imagined step, we nudge the predicted note
back towards notes the encoder really produces. Nothing is retrained: encoder and predictor are
the run's own, untouched; only a small clean-up step is inserted between imagined steps.

Three clean-ups (a `Snap`), each fitted on notes of TRAINING episodes only (scripts/snapback_fit.py):
  knn    memory of real notes. z <- (1 - alpha) z + alpha * mean(k nearest real notes of z).
         Zero training. Distance: L2 on the raw notes (default) or cosine. L2 because SIGReg
         makes the notes roughly an isotropic Gaussian, where the length of a note carries
         information that cosine would throw away, and because the drift and the planner's
         cost are both measured in L2.
  dae    a small denoiser D trained on real notes only (z + noise of a few sizes -> z).
         z <- z + alpha * (D(z) - z).
  resid  a small corrector trained on the frozen predictor's OWN multi-step errors
         (cerebellum-like: learn the typical mistake, subtract it). Input: the predicted note,
         the last note it was predicted from, and the action embedding; target: real next
         note - predicted note. z <- z + alpha * correction.

Every Snap also keeps a bank of real notes, used for the knn clean-up and, for all kinds, for a
diagnostic: how far imagined notes sit from the nearest real notes, before and after clean-up.

The hook is generic (attach): it wraps a loaded model's `predict` so that the LAST time position
of every prediction passes through any callable fn(z, emb, act_emb) -> z. Every imagined step,
in our drift measure (evaluation.open_loop) and in LeWM's planner rollout (jepa.JEPA.rollout,
called by stable-worldmodel's CEM solver through model.get_cost), goes through model.predict
and keeps only the last position, so this is the one place every imagined step passes.
The hook is stored on the instance (not as a submodule), so state_dict and the encoder are
unchanged; detach() restores the original method.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .precision import file_sha256, recording_identity  # noqa: F401  (recording_identity: used as sb.*)

KINDS = ("knn", "dae", "resid")
DEFAULT_ALPHA = {"knn": 0.3, "dae": 0.5, "resid": 1.0}
DEFAULT_K = 8
DAE_SIGMAS = (0.1, 0.2, 0.4, 0.8)  # noise sizes, as a fraction of each slot's spread


# ----------------------------------------------------------------------------- nearest real notes


def knn(z: torch.Tensor, bank: torch.Tensor, k: int, metric: str = "l2", chunk_elems: int = 1 << 26):
    """For each row of z (N, D): (mean of its k nearest bank notes (N, D), mean distance to them (N,)).
    Chunked over z so that at most chunk_elems distances are held at once (bank 50k: ~1300 rows).
    metric l2: Euclidean; cosine: nearest by angle, distance reported as 1 - cos."""
    k = min(int(k), len(bank))
    zf, bf = z.float(), bank.float()
    if metric == "cosine":
        zn, bn = nn.functional.normalize(zf, dim=-1), nn.functional.normalize(bf, dim=-1)
    elif metric == "l2":
        b2 = bf.pow(2).sum(-1)
    else:
        raise ValueError(f"metric must be l2 or cosine, got {metric!r}")
    rows = max(1, chunk_elems // max(1, len(bank)))
    means, dists = [], []
    for i in range(0, len(zf), rows):
        q = zf[i : i + rows]
        if metric == "l2":
            d2 = (q.pow(2).sum(-1, keepdim=True) - 2 * q @ bf.T + b2).clamp_min_(0)
            val, idx = torch.topk(d2, k, dim=1, largest=False)
            dists.append(val.sqrt().mean(1))
        else:
            sim = zn[i : i + rows] @ bn.T
            val, idx = torch.topk(sim, k, dim=1, largest=True)
            dists.append((1 - val).mean(1))
        means.append(bf[idx].mean(1))
    return torch.cat(means).to(z.dtype), torch.cat(dists)


# ----------------------------------------------------------------------------- the clean-ups


def mlp(d_in: int, d_out: int, hidden: int) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                        nn.Linear(hidden, d_out))
    nn.init.zeros_(net[-1].weight)  # starts as "no change": an untrained clean-up is the identity
    nn.init.zeros_(net[-1].bias)
    return net


class Snap(nn.Module):
    """Base: a bank of real notes (knn clean-up + diagnostics), alpha, and the knn settings."""

    kind = "base"

    def __init__(self, bank: torch.Tensor, alpha: float, k: int = 8, metric: str = "l2"):
        super().__init__()
        self.register_buffer("bank", bank.detach().float().clone())
        self.alpha, self.k, self.metric = float(alpha), int(k), metric

    def params(self) -> dict:
        return {"alpha": self.alpha, "k": self.k, "metric": self.metric, "dim": int(self.bank.shape[1])}

    def bank_dist(self, z: torch.Tensor) -> torch.Tensor:
        """Mean distance of each note (..., D) to its k nearest real notes (...)."""
        lead = z.shape[:-1]
        return knn(z.reshape(-1, z.shape[-1]), self.bank, self.k, self.metric)[1].reshape(lead)

    def clean(self, z, emb, act_emb):  # pragma: no cover - abstract
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, z: torch.Tensor, emb: torch.Tensor | None = None, act_emb: torch.Tensor | None = None):
        """z (N, D) predicted note; emb (N, T, D) and act_emb (N, T, A): what it was predicted from."""
        if self.alpha == 0:
            return z
        return self.clean(z, emb, act_emb).to(z.dtype)


class KnnSnap(Snap):
    kind = "knn"

    def clean(self, z, emb, act_emb):
        target, _ = knn(z, self.bank, self.k, self.metric)
        return z + self.alpha * (target - z)


class DaeSnap(Snap):
    """D(z) = unstandardize(x + net(x)), x = standardized z."""

    kind = "dae"

    def __init__(self, bank, alpha, k=8, metric="l2", hidden: int = 512):
        super().__init__(bank, alpha, k, metric)
        d = self.bank.shape[1]
        self.register_buffer("mu", self.bank.mean(0))
        self.register_buffer("sd", self.bank.std(0).clamp_min(1e-6))
        self.hidden = int(hidden)
        self.net = mlp(d, d, hidden)

    def params(self):
        return {**super().params(), "hidden": self.hidden}

    def denoise(self, z):
        x = (z.float() - self.mu) / self.sd
        return (x + self.net(x)) * self.sd + self.mu

    def clean(self, z, emb, act_emb):
        return z + self.alpha * (self.denoise(z) - z)


class ResidSnap(Snap):
    """correction = net([pred, last note, last action embedding], standardized) * out_sd."""

    kind = "resid"

    def __init__(self, bank, alpha, k=8, metric="l2", hidden: int = 512, act_dim: int | None = None):
        super().__init__(bank, alpha, k, metric)
        d = self.bank.shape[1]
        self.act_dim = int(act_dim if act_dim is not None else d)
        n_in = 2 * d + self.act_dim
        self.register_buffer("in_mu", torch.zeros(n_in))
        self.register_buffer("in_sd", torch.ones(n_in))
        self.register_buffer("out_sd", torch.ones(d))
        self.hidden = int(hidden)
        self.net = mlp(n_in, d, hidden)

    def params(self):
        return {**super().params(), "hidden": self.hidden, "act_dim": self.act_dim}

    @staticmethod
    def features(z, emb, act_emb):
        return torch.cat([z.float(), emb[:, -1].float(), act_emb[:, -1].float()], dim=-1)

    def correction(self, x):
        return self.net((x - self.in_mu) / self.in_sd) * self.out_sd

    def clean(self, z, emb, act_emb):
        if emb is None or act_emb is None:
            raise ValueError("resid snap-back needs the history notes and actions the note was predicted from")
        return z + self.alpha * self.correction(self.features(z, emb, act_emb))


CLASSES = {"knn": KnnSnap, "dae": DaeSnap, "resid": ResidSnap}


def save(snap: Snap, path: Path, meta: dict | None = None) -> Path:
    """<path>.pt (weights + bank) and <path>.json (settings, fit report, and the .pt's own hash: the
    eval needs both files and checks they belong together)."""
    path = Path(path).with_suffix(".pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": snap.kind, "params": snap.params(), "state_dict": snap.state_dict()}, path)
    info = {"kind": snap.kind, **snap.params(), "bank_size": int(len(snap.bank)), **(meta or {}),
            "pt_sha256": file_sha256(path)}
    path.with_suffix(".json").write_text(json.dumps(info, indent=2, default=float))
    return path


def load(path: str | Path, alpha: float | None = None, k: int | None = None, device="cpu") -> Snap:
    """A saved clean-up; alpha / k override the fitted defaults."""
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    p = dict(blob["params"])
    sd = blob["state_dict"]
    kw = {"k": p["k"], "metric": p["metric"]}
    if blob["kind"] in ("dae", "resid"):
        kw["hidden"] = p["hidden"]
    if blob["kind"] == "resid":
        kw["act_dim"] = p["act_dim"]
    snap = CLASSES[blob["kind"]](sd["bank"], p["alpha"], **kw)
    snap.load_state_dict(sd)
    if alpha is not None:
        snap.alpha = float(alpha)
    if k is not None:
        snap.k = int(k)
    return snap.to(device).eval().requires_grad_(False)


def resolve(spec: str, run: str | Path | None) -> Path:
    """--snapback knn -> <run>/snapback/knn.pt; anything ending in .pt is a path."""
    if spec.endswith(".pt"):
        return Path(spec).expanduser()
    if spec not in KINDS:
        raise ValueError(f"--snapback must be one of {KINDS} or a .pt file, got {spec!r}")
    if run is None:
        raise ValueError("--snapback <kind> needs --run (or give the .pt path)")
    return Path(run) / "snapback" / f"{spec}.pt"


def tag(snap: Snap, every: int = 1) -> str:
    """Folder suffix for an eval with this clean-up, e.g. snapknn30 (alpha 0.30), snapknn30k1 (1
    neighbour; left out when it is the default 8), snapknn30cos (cosine), snapdae50e2 (applied every
    2nd step). Lower-case letters and digits only, so eval_summary.py's derived-run table puts it
    next to its source run. What the name cannot show (which fit, alpha beyond two decimals) is
    caught by check_folder."""
    return (f"snap{snap.kind}{round(100 * snap.alpha)}" + (f"k{snap.k}" if snap.k != DEFAULT_K else "")
            + ("cos" if snap.metric == "cosine" else "") + (f"e{every}" if every > 1 else ""))


# ----------------------------------------------------------------------------- what a score may be trusted with


def read_fit_record(pt_path) -> dict:
    """The .json next to a clean-up's .pt. Without it nobody can tell which episodes, checkpoint or
    recording the clean-up was fitted on, so a missing or incomplete one is an error, not a warning."""
    pt, js = Path(pt_path), Path(pt_path).with_suffix(".json")
    if not js.exists():
        raise ValueError(f"no fit record {js} beside the clean-up: without it the leak and checkpoint checks cannot "
                         "run. Copy it along with the .pt, or refit with scripts/snapback_fit.py")
    rec = json.loads(js.read_text())
    missing = [k for k in ("checkpoint", "checkpoint_sha256", "fit_episodes", "recording", "pt_sha256") if not rec.get(k)]
    if missing:
        raise ValueError(f"the fit record {js} lacks {', '.join(missing)}: the leak and checkpoint checks cannot run. "
                         "Refit with scripts/snapback_fit.py")
    if rec["pt_sha256"] != file_sha256(pt):
        raise ValueError(f"the fit record {js} belongs to another fit than {pt} (hashes differ): refit, or copy both")
    return rec


def check_recording(fitted: dict, here: dict) -> None:
    """Episode ids mean nothing in another recording: the leak check would compare unrelated numbers.
    Compared by content (episode table and sampled actions): a re-chunked copy is the same recording."""
    there = fitted["recording"]
    if there.get("index_sha256") != here["index_sha256"]:
        raise ValueError(f"the clean-up was fitted on another recording ({there.get('path')}) than this eval reads "
                         f"({here['path']}): its episode ids do not match. Pass the same --h5, or refit on this one")


SETTINGS = ("drift_settings", "plan_settings", "plan_seeding")  # metrics.json keys: how each part was scored


def check_folder(prev: dict, new: dict, folder) -> None:
    """Parts of an eval run in separate calls and merge into one metrics.json. Refuse when the numbers
    already there (prev) were made with other settings than this call's (new), so that drift and
    planning under one verdict always come from one clean-up. new holds only what this call measures."""
    if "snapback" not in prev:
        raise ValueError(f"{folder} holds an eval without snap-back: pick another --name or --out")
    diff = [] if prev.get("checkpoint") == new.get("checkpoint") else ["checkpoint"]
    a, b = prev["snapback"].get("settings") or {}, new["snapback"]["settings"]
    diff += [f"{k} {a.get(k)} there, {b.get(k)} now" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    for part in SETTINGS:
        if part in new and part in prev:
            diff += _dict_diff(part, prev[part], new[part])
    if diff:
        raise ValueError(f"{folder} was scored with other settings ({'; '.join(diff)}): refusing to merge into it. "
                         "Pick another --name or --out, or delete the folder")


def _dict_diff(what: str, a: dict, b: dict) -> list[str]:
    plain = lambda v: None if v == {} else v  # no overrides = not recorded  # noqa: E731
    skip = {"checkpoint", "recording", "recording_size"}  # where copies live; their content hashes are compared
    if a.get("seeding") == b.get("seeding") == "episode":
        skip.add("batch")  # then results do not depend on it
    return [f"{what}: {k} {a.get(k)} vs {b.get(k)}" for k in sorted((set(a) | set(b)) - skip)
            if plain(a.get(k)) != plain(b.get(k))]


def comparison_problems(plain: dict, snap: dict, plain_rows=None, snap_rows=None) -> list[str]:
    """Why a snap-back eval cannot be compared with this plain eval ([] = it can). Both are metrics.json
    contents. A part only one of them has is not a problem (there is nothing to compare). Plain evals
    made before settings were recorded are checked through what they did store: the horizons, the clip
    counts and episodes, and numbers that do not depend on the predictor (copy-last, reader floor)."""
    out = []
    if "snapback" in plain:
        out.append("the 'plain' eval itself used snap-back")
    weights = [(r.get("plan_settings") or {}).get("checkpoint_sha256") for r in (plain, snap)]
    if not all(weights) and plain.get("checkpoint") != snap.get("checkpoint"):  # with both hashes: compared below
        out.append(f"checkpoint: {plain.get('checkpoint')} vs {snap.get('checkpoint')}")
    a, b = plain.get("metrics", {}), snap.get("metrics", {})
    horizons = lambda m: {k for k in m if k.startswith("drift/k") and k.endswith("/model")}  # noqa: E731
    for part in SETTINGS:  # before any numbers exist: refuse early
        if part in plain and part in snap:
            out += _dict_diff(part, plain[part], snap[part])
    if horizons(a) and horizons(b):
        if horizons(a) != horizons(b):
            out.append(f"drift horizons: {len(horizons(a))} vs {len(horizons(b))}")
        for k in ("drift_clips", "state_drift_clips", "state_drift_episodes"):
            if k in plain and k in snap and plain[k] != snap[k]:
                out.append(f"{k}: " + (f"{plain[k]} vs {snap[k]}" if not isinstance(plain[k], list) else "different episodes"))
        same = lambda k, tol: math.isclose(float(a[k]), float(b[k]), rel_tol=tol, abs_tol=1e-6)  # noqa: E731
        moved = [k for k in sorted(set(a) & set(b))
                 if (k.startswith("drift/") and k.endswith(("/copy_last", "/note_spread")) and not same(k, 1e-3))
                 or (k.startswith("pdrift/") and k.endswith("/reader") and not same(k, 1e-2))]
        if moved:
            out.append(f"drift clips: {moved[0]} {a[moved[0]]:.4f} vs {b[moved[0]]:.4f} (does not depend on the predictor)")
    if plain_rows is not None and snap_rows is not None and list(plain_rows) != list(snap_rows):
        out.append(f"planning episodes: {len(plain_rows)} vs {len(snap_rows)} rows, not the same starts")
    return out


# ----------------------------------------------------------------------------- the generic hook


class PredictHook:
    """Wraps model.predict: the last time position of every prediction goes through fn.

    every: apply fn only on every `every`-th imagined step of a rollout (1 = every step). A new
    rollout is recognised because its history does not end in the hook's previous output (in a
    rollout each step's input ends with the previous step's output, exactly).
    calls: how many times fn ran; steps: how many predictions passed through.
    enabled: False passes predictions through untouched (used for with/without comparisons)."""

    def __init__(self, fn, every: int = 1):
        if every < 1:
            raise ValueError("every must be >= 1")
        self.fn, self.every = fn, int(every)
        self.enabled = True
        self.calls = self.steps = 0
        self._t, self._last = 0, None

    def __call__(self, preds: torch.Tensor, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return preds
        self.steps += 1
        if self.every > 1:
            last = self._last
            cont = last is not None and last.shape == emb[:, -1].shape and torch.equal(emb[:, -1], last)
            self._t = self._t + 1 if cont else 1
            if self._t % self.every:
                self._last = preds[:, -1].detach()
                return preds
        self.calls += 1
        z = self.fn(preds[:, -1], emb, act_emb)
        out = torch.cat([preds[:, :-1], z[:, None].to(preds.dtype)], dim=1)
        if self.every > 1:
            self._last = out[:, -1].detach()
        return out


def attach(model, fn, every: int = 1) -> PredictHook:
    """Route every predicted step of `model` through fn(z, emb, act_emb) -> z. Returns the hook."""
    detach(model)
    hook = PredictHook(fn, every)
    original = model.predict

    def predict(emb, act_emb):
        return hook(original(emb, act_emb), emb, act_emb)

    model.__dict__["predict"] = predict  # instance attribute: not a submodule, state_dict unchanged
    model.__dict__["_snap_hook"] = hook
    return hook


def detach(model) -> None:
    model.__dict__.pop("predict", None)
    model.__dict__.pop("_snap_hook", None)


# ----------------------------------------------------------------------------- diagnostics


class PlanStats:
    """Wraps model.get_cost (the CEM solver's one call per optimisation step) to record:
    - ms per cost call, with the clean-up on (GPU synchronised);
    - on every `ref_every`-th call, the same candidates rolled out again with the hook off:
        cand_spread_snap / cand_spread_raw: spread of the candidates' final notes (mean squared
          distance from their mean, per env). Clean-up pulling everything to the same common
          state would show as snap << raw (the planner can no longer tell candidates apart);
        elite_overlap: share of the top-`topk` candidates (lowest cost) that are the same with and
          without clean-up (1 = the clean-up does not change which plans CEM keeps).
    The reference rollouts are extra work (about 1/ref_every more predictor calls) and their
    time is not counted in ms_per_cost_call. Calls with fewer than `topk` candidates are not the
    solver's (the planner audit scores three plans at a time): they pass through unrecorded."""

    def __init__(self, model, hook: PredictHook, ref_every: int = 10, topk: int = 30):
        self.model, self.hook, self.ref_every, self.topk = model, hook, int(ref_every), int(topk)
        self.reset()
        original = model.get_cost

        def get_cost(info_dict, action_candidates):
            if action_candidates.shape[1] < self.topk:
                return original(info_dict, action_candidates)
            sync()
            t0 = time.perf_counter()
            cost = original(info_dict, action_candidates)
            sync()
            self.ms.append(1000 * (time.perf_counter() - t0))
            self.n_calls += 1
            if self.ref_every and self.n_calls % self.ref_every == 1 % self.ref_every and "predicted_emb" in info_dict:
                self._reference(info_dict, action_candidates, cost)
            return cost

        model.__dict__["get_cost"] = get_cost

    def reset(self):
        self.ms, self.n_calls = [], 0
        self.spread_snap, self.spread_raw, self.overlap = [], [], []

    @torch.no_grad()
    def _reference(self, info_dict, candidates, cost):
        snap_final = info_dict["predicted_emb"][:, :, -1].float()
        self.hook.enabled = False
        try:
            ref = self.model.rollout(dict(info_dict), candidates)
            raw_cost = self.model.criterion(ref)
        finally:
            self.hook.enabled = True
        raw_final = ref["predicted_emb"][:, :, -1].float()
        spread = lambda x: (x - x.mean(1, keepdim=True)).pow(2).sum(-1).mean()  # noqa: E731
        self.spread_snap.append(float(spread(snap_final)))
        self.spread_raw.append(float(spread(raw_final)))
        k = min(self.topk, cost.shape[1])
        a = torch.topk(cost, k, dim=1, largest=False).indices
        b = torch.topk(raw_cost, k, dim=1, largest=False).indices
        same = (a[:, :, None] == b[:, None, :]).any(-1).float().mean()
        self.overlap.append(float(same))

    def result(self, prefix: str = "snapdiag/plan/") -> dict:
        out = {prefix + "cost_calls": self.n_calls}
        if self.ms:
            out[prefix + "ms_per_cost_call"] = float(np.mean(self.ms))
        if self.spread_raw:
            out[prefix + "cand_spread_snap"] = float(np.mean(self.spread_snap))
            out[prefix + "cand_spread_raw"] = float(np.mean(self.spread_raw))
            raw = float(np.mean(self.spread_raw))
            out[prefix + "cand_spread_ratio"] = float(np.mean(self.spread_snap)) / raw if raw > 1e-12 else float("nan")
            out[prefix + "elite_overlap"] = float(np.mean(self.overlap))
            out[prefix + "ref_calls"] = len(self.spread_raw)
        return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def drift_diagnostics(model, hook: PredictHook, snap: Snap, loader, history: int, k_max: int, img_size: int,
                      device) -> dict:
    """On the drift clips: distance to the nearest real notes (the snap's bank, mean over its k
    nearest) of the real future notes, the plain imagination (hook off) and the snapped one; and
    the spread of each across clips (all notes falling onto one common state = mode collapse,
    which lowers the distance but also the spread). Per horizon k."""
    from .data import prepare_pixels
    from .evaluation import open_loop

    keys = ("real", "raw", "snap")
    dist = {key: np.zeros(k_max) for key in keys}
    s1 = {key: 0 for key in keys}
    s2 = {key: np.zeros(k_max) for key in keys}
    n = 0
    for batch in loader:
        px = batch["pixels"].to(device)
        px = prepare_pixels(px, img_size) if px.dtype == torch.uint8 else px
        act = torch.nan_to_num(batch["action"].to(device).float(), 0.0)
        info = {"pixels": px, "action": act}
        if "fovea_xy" in batch:  # I07 runs
            info["fovea_xy"] = batch["fovea_xy"].to(device)
        info = model.encode(info)
        emb, act_emb = info["emb"], info["act_emb"]
        hook.enabled = False
        try:
            raw = open_loop(model, emb, act_emb, history, k_max)
        finally:
            hook.enabled = True
        notes = {"real": emb[:, history : history + k_max], "raw": raw,
                 "snap": open_loop(model, emb, act_emb, history, k_max)}
        for key, z in notes.items():
            z = z.float()
            dist[key] += snap.bank_dist(z).sum(0).double().cpu().numpy()
            s1[key] = s1[key] + z.sum(0).double().cpu()
            s2[key] += z.pow(2).sum(-1).sum(0).double().cpu().numpy()
        n += len(emb)
    out = {}
    for key in keys:
        spread = s2[key] / n - (s1[key] / n).pow(2).sum(-1).numpy()
        for k in range(1, k_max + 1):
            out[f"snapdiag/drift/k{k}/bank_dist_{key}"] = float(dist[key][k - 1] / n)
            out[f"snapdiag/drift/k{k}/spread_{key}"] = float(spread[k - 1])
    return out


# ----------------------------------------------------------------------------- fitting


def train_episodes(cfg, base=None) -> np.ndarray:
    """Episodes of the trainer's TRAINING split (everything with a clip outside the held-out set).
    base: the run's dataset (load_dataset(cfg)) if already loaded."""
    from .data import load_dataset
    from .evaluation import val_episodes

    base = base if base is not None else load_dataset(cfg)
    eps = np.unique(np.asarray(base.clip_indices)[:, 0])
    return np.setdiff1d(eps, val_episodes(base, cfg))


def pick_bank_episodes(h5_path, episodes: np.ndarray, stride: int, max_notes: int, seed: int) -> np.ndarray:
    """Random training episodes (sorted) until they hold at least max_notes frames at this stride."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(Path(h5_path).expanduser(), "r") as f:
        lens = f["ep_len"][:]
    order = np.random.default_rng(seed).permutation(episodes)
    per = np.ceil(lens[order] / stride).astype(int)
    n = int(np.searchsorted(np.cumsum(per), max_notes) + 1)
    return np.sort(order[:n])


def fit_loop(net_params, loss_fn, n: int, epochs: int, batch: int, lr: float, seed: int, device, log=print):
    """Plain AdamW over index batches; loss_fn(idx) -> scalar. Cosine lr to 0."""
    opt = torch.optim.AdamW(net_params, lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * ((n + batch - 1) // batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for i in range(0, n, batch):
            loss = loss_fn(perm[i : i + batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(perm[i : i + batch])
        if ep == 0 or ep == epochs - 1 or (ep + 1) % 10 == 0:
            log(f"  epoch {ep + 1}/{epochs}: train loss {tot / n:.4f}")


def fit_dae(bank: torch.Tensor, alpha: float, hidden=512, epochs=30, batch=1024, lr=1e-3, seed=0,
            val_frac=0.05, device="cpu", log=print, **kw) -> tuple[DaeSnap, dict]:
    """Denoiser on real notes: z + sigma * sd * eps -> z, sigma drawn from DAE_SIGMAS per note."""
    torch.manual_seed(seed)
    z = bank.float().to(device)
    n_val = int(round(val_frac * len(z)))
    perm = torch.randperm(len(z), generator=torch.Generator().manual_seed(seed)).to(device)
    va, tr = z[perm[:n_val]], z[perm[n_val:]]
    snap = DaeSnap(tr, alpha, hidden=hidden, **kw).to(device)
    sig = torch.tensor(DAE_SIGMAS, device=device)
    g = torch.Generator(device=device).manual_seed(seed)

    def loss_fn(idx):
        x = tr[idx]
        s = sig[torch.randint(len(sig), (len(x), 1), device=device, generator=g)]
        noisy = x + s * snap.sd * torch.randn(x.shape, device=device, generator=g)
        return ((snap.denoise(noisy) - x) / snap.sd).pow(2).mean()

    snap.train()
    fit_loop(snap.net.parameters(), loss_fn, len(tr), epochs, batch, lr, seed, device, log)
    snap.eval()
    report = {"n_train": len(tr), "n_val": n_val}
    with torch.no_grad():
        gv = torch.Generator(device=device).manual_seed(seed + 1)
        for s in DAE_SIGMAS:
            noisy = va + s * snap.sd * torch.randn(va.shape, device=device, generator=gv)
            report[f"val_mse_noisy_sigma{s}"] = float(((noisy - va) / snap.sd).pow(2).mean())
            report[f"val_mse_denoised_sigma{s}"] = float(((snap.denoise(noisy) - va) / snap.sd).pow(2).mean())
        report["val_mse_clean_input"] = float(((snap.denoise(va) - va) / snap.sd).pow(2).mean())
    # the bank kept with the snap is all real notes (diagnostics use it too)
    snap.bank = z
    return snap.requires_grad_(False), report


@torch.no_grad()
def resid_pairs(model, emb: torch.Tensor, act_emb: torch.Tensor, history: int, k: int, snap: Snap | None = None,
                start: int | None = None):
    """Inputs (B*k, 2D+A) and targets (B*k, D) for the residual corrector from one batch of clips:
    roll the frozen predictor k steps from `start` real notes (default: `history`, as our drift measure;
    1 = as the planner, which sees only the current frame) with a context of at most `history`; the
    imagined frames are the same either way. Open loop, the planner's indexing: each step's target = real next note - predicted note. With snap, the fed-back notes are the
    corrected ones (what the corrector will see at eval time: a second, DAgger-style round)."""
    start = history if start is None else int(start)
    if not 1 <= start <= history:
        raise ValueError(f"start must be in 1..{history}, got {start}")
    notes, xs, ys = emb[:, history - start : history], [], []
    for step in range(k):
        j = history + step
        ctx = notes[:, -history:]
        a = act_emb[:, j - ctx.shape[1] : j]
        raw = model.predict(ctx, a)[:, -1]
        xs.append(ResidSnap.features(raw, ctx, a))
        ys.append(emb[:, j].float() - raw.float())
        nxt = raw if snap is None else snap(raw, ctx, a)
        notes = torch.cat([notes, nxt[:, None]], dim=1)
    return torch.cat(xs), torch.cat(ys)


def fit_resid(snap: ResidSnap, X: torch.Tensor, Y: torch.Tensor, epochs=30, batch=1024, lr=1e-3, seed=0,
              val_frac=0.05, device="cpu", log=print, set_norm: bool = True) -> dict:
    """Train snap's corrector on (X, Y) (the error, in note units). Loss: MSE of the remaining error."""
    torch.manual_seed(seed)
    X, Y = X.float().to(device), Y.float().to(device)
    n_val = int(round(val_frac * len(X)))
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)).to(device)
    va, tr = perm[:n_val], perm[n_val:]
    snap.to(device)
    if set_norm:
        snap.in_mu.copy_(X[tr].mean(0))
        snap.in_sd.copy_(X[tr].std(0).clamp_min(1e-6))
        snap.out_sd.copy_(Y[tr].std(0).clamp_min(1e-6))
    snap.requires_grad_(False)
    snap.net.requires_grad_(True)
    snap.train()
    Xtr, Ytr = X[tr], Y[tr]
    fit_loop(snap.net.parameters(), lambda idx: (snap.correction(Xtr[idx]) - Ytr[idx]).pow(2).mean(),
             len(tr), epochs, batch, lr, seed, device, log)
    snap.eval().requires_grad_(False)
    with torch.no_grad():
        before = float(Y[va].pow(2).sum(-1).mean()) if n_val else float("nan")
        after = float((Y[va] - snap.correction(X[va])).pow(2).sum(-1).mean()) if n_val else float("nan")
    return {"n_train": int(len(tr)), "n_val": n_val, "val_err_sq_before": before, "val_err_sq_after": after}


# ----------------------------------------------------------------------------- the verdict


PROTOCOL = ("settings other than the defaults are chosen on the dev split (plan/dev/*: the extra starts of a "
            "--plan-extra 400 pass) and reported on the first 200 starts (plan/first200/*), which are never used to choose")


def tuned(settings: dict | None) -> list[str]:
    """Which eval settings are not the defaults, which were fixed before any score existed ([] = none)."""
    s = settings or {}
    default = {"alpha": DEFAULT_ALPHA.get(s.get("kind")), "k": DEFAULT_K, "metric": "l2", "every": 1}
    return [f"{k} {s[k]}" for k, v in default.items() if k in s and s[k] != v]


def dev_metrics(res: dict, n_report: int) -> dict:
    """plan/dev/*: success on the extra starts only (position n_report and up of a run_planning result),
    the rows settings are chosen on. {} if the pass had none."""
    from .cube_planning import subset_result, summarize

    dev = np.asarray(res["position"]) >= n_report
    if not dev.any():
        return {}
    sub = subset_result(res, dev)
    return {"plan/dev/" + k[len("plan/"):]: v for k, v in summarize(sub["success"], sub).items()}


def snap_verdict(src: dict, snap: dict, settings: dict | None = None) -> dict:
    """The drift rule (CLAUDE.md) for a snap-back eval against the plain eval of the SAME checkpoint
    (same drift clips, same planning episodes). The encoder is untouched, so the readers cannot
    move; what remains of the rule is: a clean-up that makes the dreams drift further has not won,
    whatever it does to planning. Deltas are snap - plain; drift is the largest horizon both have.
    Planning is read from the first 200 starts (the rows we report; the extra ones of a 600-start
    pass are the dev split that settings are chosen on) when both evals keep them apart.
    settings (metrics.json's snapback.settings): if they are not the defaults and the eval has no
    plan/dev/* score, they cannot have been chosen on the dev split, so planning gets no verdict."""
    ks = [int(k.split("/")[1][1:]) for k in snap if k.startswith("pdrift/k") and k.endswith("/pos_self_cm/model")]
    kmax = max([k for k in ks if f"pdrift/k{k}/pos_self_cm/model" in src], default=None)
    out = {}
    keys = {"plan_all": "plan/all/success", "plan_turn_needed": "plan/turn_needed/success",
            "plan_turn_needed_pose15": "plan/turn_needed/success_pose15"}
    first = "plan/first200/"
    if first + "all/success" in src and first + "all/success" in snap:
        keys = {n: first + k[len("plan/"):] for n, k in keys.items()}
    if kmax is not None:
        keys.update({f"pos_self_cm_k{kmax}": f"pdrift/k{kmax}/pos_self_cm/model",
                     f"pos_cm_k{kmax}": f"pdrift/k{kmax}/pos_cm/model", f"drift_k{kmax}": f"drift/k{kmax}/model"})
    for name, key in keys.items():
        if key in src and key in snap:
            out[name] = float(snap[key]) - float(src[key])
    worse = [n for n in (f"pos_self_cm_k{kmax}", f"drift_k{kmax}") if out.get(n, 0) > 0]
    if kmax is None:
        out["verdict"] = "no drift numbers in both evals: the drift rule cannot be checked"
    elif worse:
        out["verdict"] = f"not a win (dream drift worse: {', '.join(worse)})"
    elif "plan_all" in out and tuned(settings) and "plan/dev/all/success" not in snap:
        out["verdict"] = (f"no planning verdict: drift not worse, but {', '.join(tuned(settings))} is not the default and has "
                          "no dev-split score (plan with --plan-extra 400; docs/ideas/I14-snap-back.md)")
    elif out.get("plan_all", 0) > 0:
        out["verdict"] = "ok by the drift rule: drift not worse, planning up"
    else:
        out["verdict"] = "ok by the drift rule (drift not worse), no planning gain"
    return out


def planning_rows(folder) -> list[int] | None:
    """The recording rows of the planning episodes an eval scored (planning_episodes.csv)."""
    import csv

    p = Path(folder) / "planning_episodes.csv"
    if not p.exists():
        return None
    with open(p) as f:
        return [int(r["row"]) for r in csv.DictReader(f)]
