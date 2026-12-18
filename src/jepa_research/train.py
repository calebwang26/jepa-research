"""One training entry point for every experiment. Config-driven, plain PyTorch.

Usage:
  uv run python -m jepa_research.train configs/cube.yaml anti_collapse=vicreg aux_loss=idm seed=1

Arguments are applied left to right on top of configs/base.yaml: a *.yaml file is
merged in, a key=value pair overrides one setting (dotted keys work: trainer.epochs=30).

What one training step does (the same recipe as LeWM's Lightning code; the
parity test in tests/test_parity.py checks that step for step):
  1. encode every frame of the clip into a note z         (LeWM's model.encode)
  2. predict notes 2..4 from notes 1..3 and their actions  (LeWM's model.predict)
  3. loss = prediction error + every extra LossTerm         (anti_collapse, aux_loss, sur)
     steps 1-3 run under bf16 autocast (= Lightning's precision "bf16-mixed")
  4. backpropagate, clip the total gradient norm to 1.0
  5. AdamW step, then advance the learning-rate schedule (once per batch)
  6. update the EMA target, if anti_collapse=ema_target; LossTerm.after_step hooks
  7. LossTerm.edit_weights hooks (evo's slot resets); nothing by default
  8. update the slow weight averages, if consolidate.enabled (I19, consolidate.py); never trained
"""

from __future__ import annotations

import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from .data import build_data, prepare_pixels
from .lewm import REPO_ROOT, build_model, model_config
from .metrics import dead_slots, effective_rank, n_components
from .regularizers import (
    EMATarget,
    Forward,
    LossTerm,
    StepContext,
    build_anti_collapse,
    build_aux,
    build_evo,
    build_sur,
)
from .consolidate import Consolidator
from .distractor import run_suffix as distractor_suffix
from .contact_gate import resolve_contact_gate
from .contact_gate import run_suffix as gate_suffix
from .fovea import cls_features
from .fovea import enabled as fovea_enabled
from .fovea import run_suffix as fovea_suffix
from .regularizers.body import build_contact
from .regularizers.streams import build_streams, resolve_streams, run_suffix
from .runlog import RunLog

BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"


# ----------------------------------------------------------------------------- config & seeds


def load_config(args: list[str]) -> DictConfig:
    cfg = OmegaConf.load(BASE_CONFIG)
    for a in args:
        if a.endswith((".yaml", ".yml")):
            cfg = OmegaConf.merge(cfg, OmegaConf.load(a))
        else:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([a]))
    resolve_streams(cfg)  # block ranges -> explicit [lo, hi], so the saved config.yaml names exact dims
    resolve_contact_gate(cfg)  # I17 (B): the gate's body range, explicit too
    if not cfg.get("run_name"):
        sur = "-sur" if cfg.get("sur") and cfg.sur.get("enabled") else ""
        if sur and cfg.sur.get("detach_notes"):
            sur += "pred"  # SUR pushes only the predictor, not the encoder: -surpred
        evo = "-evo" if cfg.get("evo") and cfg.evo.get("enabled") else ""
        if evo and cfg.evo.get("detach_judge"):
            evo += "dj"  # evo's own judge on stop-gradient notes: -evodj, -evodjveto
        if evo and (cfg.evo.get("fitness", "jvp"), cfg.evo.get("select", "patience"),
                    cfg.evo.get("rebirth", "random")) != ("jvp", "patience", "random"):
            # rebirth into a new axis: -evospan, -evodjspan; other competitive parts: -evocomp, -evodjcomp
            evo += "span" if cfg.evo.get("rebirth") == "span" else "comp"
        if evo and cfg.evo.get("dream_veto"):
            evo += "veto"
        rs = "-rs" if cfg.get("surprise") and cfg.surprise.get("enabled") else ""
        aux = cfg.aux_loss + ("shuf" if cfg.aux_loss == "idm" and cfg.idm.get("shuffle_actions") else "")
        dis = distractor_suffix(cfg)  # I13 phase 2: -dfixed, -ddrift, -dflicker
        roll = f"-roll{rollout_k(cfg)}" if rollout_k(cfg) > 1 else ""  # dreaming while awake: -roll3
        fov = fovea_suffix(cfg)  # I07 look where you act: -fovea
        cfg.run_name = f"{cfg.env_name}-{cfg.anti_collapse}-{aux}{run_suffix(cfg)}{gate_suffix(cfg)}{roll}{sur}{evo}{rs}{dis}{fov}-s{cfg.seed}"
    return cfg


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Python, NumPy and torch (CPU + every GPU) RNGs. Dataloader workers are
    seeded from the loader's own generator (data.py).

    deterministic=True also forces deterministic GPU kernels: bit-identical
    reruns, but slower. Off by default; with it off, reruns with the same seed
    agree closely but not to the last bit.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------- learning-rate schedule


def lr_factor(step: int, total_steps: int, warmup_frac: float = 0.01) -> float:
    """Multiplier on the base lr at `step` (0-based, counted in batches).

    Same curve as stable_pretraining's LinearWarmupCosineAnnealingLR with the
    defaults LeWM gets: rise linearly from 0 over the first 1% of steps, then
    follow half a cosine down to 0 at the last step. LeWM's config says
    interval "epoch", but stable_pretraining steps it after EVERY batch, so we do too.
    """
    warmup = max(1, int(warmup_frac * total_steps))
    if step < warmup:
        return step / warmup
    return (1 + math.cos(math.pi * (step - warmup) / (total_steps - warmup))) / 2


# ----------------------------------------------------------------------------- the JEPA forward pass


def rollout_k(cfg: DictConfig) -> int:
    """rollout.k: 1 = off (the ordinary one-step loss); k > 1 = clips of history_size + k frames,
    one-step loss on every window plus a k-step dream loss."""
    r = cfg.get("rollout")
    return int(r.k) if r else 1


def check_rollout(cfg: DictConfig) -> None:
    k = rollout_k(cfg)
    if k < 1:
        raise ValueError(f"rollout.k must be >= 1, got {k}")
    if k == 1:
        return
    if cfg.num_preds != 1:
        raise ValueError("rollout.k > 1 assumes num_preds == 1 (the clip grows to history_size + k)")
    for key, what in (("sur.enabled", "SUR"), ("evo.enabled", "evo"), ("surprise.enabled", "surprise weights")):
        if OmegaConf.select(cfg, key):
            raise ValueError(f"rollout.k > 1 with {what} is not supported yet (refused rather than guessed)")


def check_fovea(cfg: DictConfig) -> None:
    """I07 fovea: refuse the combinations whose code paths encode frames without a fovea centre,
    rather than silently training a different model. Works with: idm/bc, SUR, streams (slow and
    prog), rollout.k > 1 (every frame of the longer clip carries its centre), surprise weights,
    the distractor (painted on the raw frame in the reader, before the model cuts the crop, so the
    fovea sees the square whenever it is near the hand, exactly as the full frame does)."""
    if not fovea_enabled(cfg):
        return
    if cfg.data.get("reader", "frames") != "frames":
        raise ValueError("data.fovea needs data.reader=frames (it adds each frame's hand position, fovea_xy)")
    if cfg.data.fovea.get("P") is None:
        raise ValueError("data.fovea.enabled needs data.fovea.P, the camera matrix (set in configs/cube.yaml)")
    if cfg.anti_collapse == "ema_target":
        raise ValueError("data.fovea with anti_collapse=ema_target is not supported: the EMA copy encodes "
                         "pixels without the fovea (refused rather than guessed)")
    if OmegaConf.select(cfg, "evo.enabled"):
        raise ValueError("data.fovea with evo is not supported: evo re-encodes frames through the bare encoder "
                         "(refused rather than guessed)")


class _PlannerNorm:
    """BatchNorm in the predictor head on its running statistics (what the planner uses),
    without updating them; dropout untouched. For the dream steps of the rollout loss."""

    def __init__(self, model):
        self.bns = [m for m in model.pred_proj.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]

    def __enter__(self):
        self.was = [m.training for m in self.bns]
        for m in self.bns:
            m.eval()

    def __exit__(self, *exc):
        for m, w in zip(self.bns, self.was):
            m.train(w)


def jepa_forward(model, batch: dict, cfg: DictConfig, ema: EMATarget | None = None):
    """Steps 1-2. A line-for-line copy of LeWM's lejepa_forward (third_party/le-wm/train.py),
    except that targets come from the EMA copy when there is one."""
    H, n = cfg.history_size, cfg.num_preds
    batch = dict(batch)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)  # NaN at sequence boundaries

    pixels, later = batch["pixels"], None
    if cfg.get("streams") and cfg.streams.get("prog") and cfg.streams.prog.enabled:
        # streams.prog: the later frame goes through the encoder in the SAME pass as the clip.
        # The projector has BatchNorm; a separate pass would normalise it with other batch
        # statistics, and the ranking loss could be met by that offset alone.
        if "pixels_later" not in batch:
            raise ValueError("streams.prog needs the later frame (pixels_later, later_dt) in every batch")
        T = pixels.size(1)
        batch["pixels"] = torch.cat([pixels, batch["pixels_later"]], dim=1)
        fov = batch.get("fovea_xy")
        if fov is not None:  # I07: the later frame's own fovea centre
            batch["fovea_xy"] = torch.cat([fov, batch["fovea_xy_later"]], dim=1)
        out = model.encode(batch)
        out["emb"], later = out["emb"][:, :T], out["emb"][:, T:]
        batch["pixels"] = pixels
        if fov is not None:
            batch["fovea_xy"] = fov
    else:
        out = model.encode(batch)
    emb, act_emb = out["emb"], out["act_emb"]
    k = rollout_k(cfg)
    if k == 1:
        ctx_emb, ctx_act = emb[:, :H], act_emb[:, :H]
        tgt_emb = (ema.encode(batch["pixels"]) if ema is not None else emb)[:, n:]
        pred_emb = model.predict(ctx_emb, ctx_act)
        fwd = Forward(emb, act_emb, batch["action"], ctx_emb, ctx_act, pred_emb, tgt_emb)
        pred_loss = (pred_emb - tgt_emb).pow(2).mean()
    else:
        fwd, pred_loss = _rollout_forward(model, emb, act_emb, batch, cfg, ema, k)
    if later is not None:
        fwd.extra.update(later_emb=later, later_dt=batch["later_dt"])
    for key in ("body", "contact"):  # I17: the robot's own proprioception, only in batches that carry it
        if key in batch:
            fwd.extra[key] = batch[key]
    return fwd, pred_loss


def _rollout_forward(model, emb, act_emb, batch, cfg, ema, k):
    """rollout.k > 1. The clip has H + k frames.
    One-step loss: the ordinary loss on each of the k windows of H + 1 frames (one predictor
    call, windows stacked along the batch), so every real frame is a target, as in sleep's nap.
    Dream: from the first H real notes, k steps on the predictor's own guesses with the recorded
    actions (sleep.dream, the planner's indexing); its loss over steps 2..k (step 1 is window 0's
    last guess, already in the one-step loss) goes to fwd.extra["rollout_loss"]. Targets are the
    same notes the one-step loss uses, with the same gradient (none blocked under SIGReg; the
    EMA copy's under ema_target). Forward's ctx/pred/tgt fields hold window 0, so terms that read
    them (IDM's predictor term) see exactly what they see at k = 1."""
    from .sleep import dream  # sleep imports this module

    H, B = cfg.history_size, emb.size(0)
    if emb.size(1) != H + k:
        raise ValueError(f"rollout.k={k} needs clips of history_size + k = {H + k} frames, got {emb.size(1)}")
    tgt_src = ema.encode(batch["pixels"]) if ema is not None else emb
    win = lambda x, o: torch.cat([x[:, w + o : w + o + H] for w in range(k)], dim=0)  # noqa: E731
    pred_all = model.predict(win(emb, 0), win(act_emb, 0))         # (k*B, H, D), window-major
    tgt_all = win(tgt_src, 1)
    pred_loss = (pred_all - tgt_all).pow(2).mean()
    with _PlannerNorm(model):
        guess = dream(model, emb, act_emb, H, k)                    # (B, k, D)
    per_step = (guess[:, 1:] - tgt_src[:, H + 1 : H + k]).pow(2).mean(dim=(0, 2))  # steps 2..k
    fwd = Forward(emb, act_emb, batch["action"], emb[:, :H], act_emb[:, :H], pred_all[:B], tgt_all[:B])
    fwd.extra.update(rollout_loss=per_step.mean(), rollout_steps=per_step.detach())
    return fwd, pred_loss


def compute_pred_loss(fwd: Forward, pred_loss: torch.Tensor, batch: dict):
    """The prediction loss used for training, plus extra logs. With surprise
    weights (I02, surprise.py) each clip counts by how much the world really
    changed; `pred_loss` stays the plain average so every arm logs the same metric."""
    if "clip_weight" not in batch:
        return pred_loss, {}
    from .surprise import weighted_pred_loss

    w = weighted_pred_loss(fwd.pred_emb, fwd.tgt_emb, batch["clip_weight"])
    return w, {"surprise/pred_loss_weighted": w.detach(), "surprise/batch_weight_mean": batch["clip_weight"].float().mean()}


def compute_losses(model, terms: list[LossTerm], batch, cfg, ema=None, rank: bool = False):
    """Step 3: base prediction loss + every LossTerm. Returns (total, scalars to log).
    rank: also log the effective rank of this batch's notes (a train-time estimate of val's
    z_eff_rank: fewer, correlated frames, so lower in absolute terms; compare runs with it)."""
    fwd, pred_loss = jepa_forward(model, batch, cfg, ema)
    fwd.terms = {t.name: t for t in terms}
    train_pred, extra = compute_pred_loss(fwd, pred_loss, batch)
    total, logs = train_pred, {"pred_loss": pred_loss.detach(), **extra}
    if "rollout_loss" in fwd.extra:  # rollout.k > 1: the dream loss, steps 2..k
        total = total + cfg.rollout.weight * fwd.extra["rollout_loss"]
        logs["rollout/loss"] = fwd.extra["rollout_loss"].detach()
        logs.update({f"rollout/mse_k{j + 2}": v for j, v in enumerate(fwd.extra["rollout_steps"])})
    for term in terms:
        res = term(model, fwd)
        total = total + res["loss"]
        logs.update({f"{term.name}/{k}": v.detach() for k, v in res.items()})
    logs["loss"] = total.detach()
    if rank:
        z = fwd.emb.detach().flatten(0, 1)
        logs["z_eff_rank_batch"] = effective_rank(z)
        logs["z_pcs99_batch"] = n_components(z, 0.99)  # directions holding 99% of the variance
        for term in terms:  # stream blocks: effective rank of the block and of the rest of the note
            if hasattr(term, "rank_logs"):
                logs.update({f"{term.name}/{k}": v for k, v in term.rank_logs(z).items()})
    return total, logs


# ----------------------------------------------------------------------------- trainer


class Trainer:
    def __init__(self, cfg: DictConfig, data=None, run_dir: Path | None = None):
        self.cfg = cfg
        check_rollout(cfg)
        check_fovea(cfg)
        seed_everything(cfg.seed, cfg.deterministic)
        self.device = pick_device(cfg.trainer.device)
        self.amp = cfg.trainer.precision == "bf16"

        self.data = data if data is not None else build_data(cfg)
        steps_per_epoch = len(self.data.train)
        self.total_steps = cfg.trainer.epochs * steps_per_epoch
        if cfg.trainer.get("max_steps"):
            self.total_steps = min(self.total_steps, cfg.trainer.max_steps)

        # model init happens after seeding, so it depends on `seed` only
        self.model_cfg = model_config(cfg, self.data.action_dim)
        self.model = build_model(self.model_cfg).to(self.device)
        packed_action = cfg.data.dataset.frameskip * self.data.action_dim
        anti_terms, self.ema = build_anti_collapse(cfg, self.model, self.total_steps)
        terms = anti_terms + build_aux(cfg, packed_action) + build_streams(cfg, packed_action) + build_sur(cfg)
        terms += build_contact(cfg)  # I17 (B): BCE on the gated model's contact head; [] when off
        terms += build_evo(cfg, self.total_steps, packed_action)
        self.terms = torch.nn.ModuleList(terms).to(self.device)
        if self.ema is not None:
            self.ema.to(self.device)
        # I19: a slow weight average of the model, for imagination at test time (None = off).
        # Rides along: no run-name suffix; written as <run>/derived/<run>-cons at epoch ends
        cons = cfg.get("consolidate")
        self.cons = Consolidator(cfg, self.model, self.total_steps) if cons and cons.get("enabled") else None

        # every trainable parameter: the model plus any LossTerm's own (e.g. IDM head)
        self.params = [p for p in [*self.model.parameters(), *self.terms.parameters()] if p.requires_grad]
        # clipped as their own group, so they can't shrink the model's step (evo's detached judge)
        iso = {id(p) for t in self.terms for p in t.isolated_params()}
        self.clip_groups = [g for g in ([p for p in self.params if id(p) not in iso],
                                        [p for p in self.params if id(p) in iso]) if g]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, self.total_steps, cfg.schedule.warmup_frac)
        )

        self.step, self.epoch = 0, 0
        self.events: list[tuple[str, dict]] = []  # weight edits not yet written to CSV
        self.batch_in_epoch = 0  # batches of the current epoch already trained
        self.run_dir = Path(run_dir) if run_dir else REPO_ROOT / cfg.output_dir / cfg.run_name
        self.ckpt_dir = self.run_dir / "checkpoints"

    # -- one optimizer step ----------------------------------------------------------
    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    def to_device(self, batch: dict) -> dict:
        """Move a batch to the device. uint8 pixels (data.reader=frames) get
        LeWM's normalize/resize here, on the GPU, instead of in the workers."""
        out = {k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        for k in out:
            if k.startswith("pixels") and torch.is_tensor(out[k]):
                out[k] = prepare_pixels(out[k], self.cfg.img_size)
        return out

    def train_step(self, batch: dict) -> dict:
        lr = self.opt.param_groups[0]["lr"]  # the lr this step uses
        with self.autocast():
            # rank only on steps that get a train.csv row: it needs a GPU -> CPU copy
            nxt = self.step + 1
            rank = nxt % self.cfg.trainer.log_every == 0 or nxt == self.total_steps
            loss, logs = compute_losses(self.model, list(self.terms), batch, self.cfg, self.ema, rank=rank)
        loss.backward()
        # the first group is everything but isolated params; its norm is the one logged
        grad_norm = [torch.nn.utils.clip_grad_norm_(g, self.cfg.trainer.grad_clip) for g in self.clip_groups][0]
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        if self.ema is not None:
            logs["ema_momentum"] = self.ema.update(self.model, self.step)
        for term in self.terms:
            term.after_step(self.step)
        ctx = StepContext(self.step, self.model, {t.name: t for t in self.terms}, self.opt, batch, self.ema)
        for term in self.terms:
            self.events += [(term.name, e) for e in term.edit_weights(ctx)]
        if self.cons is not None:
            self.cons.after_step(self.model, self.step, batch, self.autocast(), self.ema)
        logs.update(lr=lr, grad_norm=grad_norm)
        return logs

    # -- validation ------------------------------------------------------------------
    @torch.no_grad()
    def validate(self) -> dict:
        """Same losses as training on the fixed validation clips (eval mode: no
        dropout, BatchNorm running stats), plus collapse metrics on the notes z and
        on the CLS token under the projector (to catch hidden collapse, P4)."""
        self.model.eval()
        self.terms.eval()
        sums, n, zs, clss = {}, 0, [], []
        for batch in self.data.val:
            batch = self.to_device(batch)
            with self.autocast():
                _, logs = compute_losses(self.model, list(self.terms), batch, self.cfg, self.ema)
                # cls = what the projector reads: the CLS token, or [CLS_full, CLS_fovea] with I07's fovea
                xy = batch["fovea_xy"][:, 0] if "fovea_xy" in batch else None
                cls = cls_features(self.model, batch["pixels"][:, 0].float(), xy)
                z = self.model.projector(cls)
                if hasattr(self.model, "normalize_ring"):  # I15 ring: the note as model.encode returns it
                    z = self.model.normalize_ring(z)
            bsz = batch["pixels"].size(0)
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + float(v) * bsz
            n += bsz
            zs.append(z.float().cpu())
            clss.append(cls.float().cpu())
        self.model.train()
        self.terms.train()

        out = {k: v / n for k, v in sums.items()}
        for name, mat in (("z", torch.cat(zs)), ("cls", torch.cat(clss))):
            out[f"{name}_eff_rank"] = effective_rank(mat)
            d = dead_slots(mat)
            out[f"{name}_dead_slots"] = d["n_dead"]
            out[f"{name}_median_std"] = d["median_std"]
        return out

    # -- checkpoints -----------------------------------------------------------------
    def save(self, mid_epoch: bool = False) -> None:
        """Two kinds of file in run_dir/checkpoints/:
        weights_epoch_N.pt + config.json  LeWM's own format (state_dict + model config),
                                          so LeWM's eval and stable-worldmodel's
                                          load_pretrained can load it directly.
        resume.pt                         everything needed to continue training exactly
                                          where it stopped (optimizer, schedule, RNGs,
                                          position inside the epoch, loss terms' own
                                          generators). Also written mid-epoch.
        """
        import json

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        (self.ckpt_dir / "config.json").write_text(
            json.dumps(OmegaConf.to_container(self.model_cfg, resolve=True), indent=2)
        )
        if not mid_epoch:
            torch.save(self.model.state_dict(), self.ckpt_dir / f"weights_epoch_{self.epoch}.pt")
            keep = self.cfg.checkpoint.keep_last
            old = sorted(self.ckpt_dir.glob("weights_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
            for p in old[:-keep] if keep else []:
                p.unlink()
            if self.cons is not None:  # <run>/derived/<run>-<kind>/, same format
                self.cons.save(self)

        state = {
            "model": self.model.state_dict(),
            "terms": self.terms.state_dict(),
            "ema": self.ema.state_dict() if self.ema is not None else None,
            **({"consolidate": self.cons.state_dict()} if self.cons is not None else {}),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "term_generators": self._term_generators(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "loader": self.data.train.generator.get_state(),  # seeds workers only
            },
        }
        tmp = self.ckpt_dir / "resume.pt.tmp"
        torch.save(state, tmp)
        tmp.replace(self.ckpt_dir / "resume.pt")  # never leave a half-written file
        self._last_save = time.time()

    def _term_generators(self) -> dict:
        """torch.Generators that loss terms keep as plain attributes (e.g. SUR's
        slot sampler): not in state_dict, so saved here by term index + name."""
        return {
            f"{i}.{name}": g.get_state()
            for i, term in enumerate(self.terms)
            for name, g in vars(term).items()
            if isinstance(g, torch.Generator)
        }

    def _save_due(self) -> bool:
        c = self.cfg.checkpoint
        if c.get("every_steps") and self.step % c.every_steps == 0:
            return True
        return bool(c.get("every_minutes")) and time.time() - self._last_save >= 60 * c.every_minutes

    def try_resume(self) -> bool:
        path = self.ckpt_dir / "resume.pt"
        if not (self.cfg.resume and path.exists()):
            return False
        s = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(s["model"])
        self.terms.load_state_dict(s["terms"])
        if self.ema is not None:
            self.ema.load_state_dict(s["ema"])
        if self.cons is not None and "consolidate" in s:
            self.cons.load_state_dict(s["consolidate"])
        self.opt.load_state_dict(s["opt"])
        self.sched.load_state_dict(s["sched"])
        self.step, self.epoch = s["step"], s["epoch"]
        self.batch_in_epoch = s.get("batch_in_epoch", 0)
        for key, state in s.get("term_generators", {}).items():
            i, name = key.split(".", 1)
            getattr(self.terms[int(i)], name).set_state(state.cpu())  # map_location moved it to the GPU
        random.setstate(s["rng"]["python"])
        np.random.set_state(s["rng"]["numpy"])
        torch.set_rng_state(s["rng"]["torch"].cpu())
        if s["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all([c.cpu() for c in s["rng"]["cuda"]])
        self.data.train.generator.set_state(s["rng"]["loader"].cpu())
        return True

    # -- the loop --------------------------------------------------------------------
    @staticmethod
    def _catch_sigterm() -> dict:
        """On SIGTERM (spot reclaim, `kill`) finish the current step, save, exit."""
        stop = {"now": False, "prev": None}
        try:
            stop["prev"] = signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
        except ValueError:  # not the main thread (e.g. some test runners): no handler
            pass
        return stop

    def fit(self) -> dict:
        cfg = self.cfg
        resumed = self.try_resume()
        log = RunLog(self.run_dir, cfg)
        print(
            f"[train] {cfg.run_name}: {self.total_steps} steps on {self.device}, "
            f"{self.data.n_train_episodes} train / {self.data.n_val_episodes} val episodes"
            + (f", resumed at epoch {self.epoch}" if resumed else ""),
            flush=True,
        )
        t_start = self._last_save = time.time()
        stop = self._catch_sigterm()
        sampler = self.data.train.sampler
        bs = self.data.train.batch_size
        if self.batch_in_epoch and not hasattr(sampler, "set_epoch"):
            raise RuntimeError("mid-epoch resume needs the EpochSampler from data.train_loader")
        self.model.train()
        last_val = {}
        while self.step < self.total_steps:
            t_last, since = time.time(), 0
            if hasattr(sampler, "set_epoch"):  # same order as an uninterrupted run, minus batches done
                sampler.set_epoch(self.epoch, skip=self.batch_in_epoch * bs)
            for batch in self.data.train:
                batch = self.to_device(batch)
                logs = self.train_step(batch)
                self.batch_in_epoch += 1
                since += 1
                for name, event in self.events:  # e.g. evo_events.csv: one row per slot reset
                    log.log(f"{name}_events", self.step, event)
                self.events.clear()
                if self.step % cfg.trainer.log_every == 0 or self.step == self.total_steps:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                        logs["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                    logs["sec_per_step"] = (time.time() - t_last) / since
                    logs["epoch"] = self.epoch
                    log.log("train", self.step, logs)
                    t_last, since = time.time(), 0
                if stop["now"]:  # spot interruption / kill: save where we are and exit
                    self.save(mid_epoch=True)
                    print(f"[train] SIGTERM: saved at step {self.step}, exiting", flush=True)
                    raise SystemExit(143)
                if self.step >= self.total_steps:
                    break
                if self._save_due():
                    self.save(mid_epoch=True)
            self.epoch += 1
            self.batch_in_epoch = 0
            last_val = {"epoch": self.epoch, **self.validate()}
            log.log("val", self.step, last_val)
            print(f"[train] epoch {self.epoch} step {self.step}: " + ", ".join(
                f"{k}={v:.4g}" for k, v in last_val.items() if k in ("loss", "pred_loss", "z_eff_rank", "z_dead_slots")
            ), flush=True)
            if self.epoch % cfg.checkpoint.every_epochs == 0 or self.step >= self.total_steps:
                self.save()

        if stop["prev"] is not None:
            signal.signal(signal.SIGTERM, stop["prev"])
        summary = {"wall_clock_min": (time.time() - t_start) / 60, "steps": self.step, **last_val}
        if self.device.type == "cuda":
            summary["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        OmegaConf.save(OmegaConf.create(summary), self.run_dir / "summary.yaml")
        log.close()
        return summary


def main(argv: list[str] | None = None) -> dict:
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    return Trainer(cfg).fit()


if __name__ == "__main__":
    main()
