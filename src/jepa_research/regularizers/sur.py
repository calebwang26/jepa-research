"""SUR: Slot-Usefulness Regularization (brief Section 5.1-5.5, Phase 3 core).

The idea in plain words: every slot of the notes z must visibly move the
predicted future (a floor), but no slot's effect may snowball as the dream goes
on (a growth ceiling).

How one step works:
  1. Pick a few slots at random (cost control: n_slots of the D slots).
  2. For each picked slot i, nudge the CURRENT note (last context frame) by one
     typical amount, sigma_i (its std across the batch), and ask "how far does
     the predicted future move?" A JVP answers this exactly, to first order,
     without building the whole Jacobian: one forward pass carries the nudge
     along with the values.
  3. Divide by the normal spread of the predictions, so r_i is unitless:
     r_i(k) = ||J_k[:, i]|| * sigma_i / spread(F_k)
     "nudging slot i by a typical amount moves the k-step future by r_i of its
     usual spread."
  4. Penalties (hinges, like a ReLU with a bias):
     floor   mean_i max(0, 1 - max_k r_i(k) / m)^2     dead weight (relative form;
             "absolute" = max(0, m - r)^2 was the first version: with m ~ 0.03 its
             square is ~1e-5 against a prediction loss of ~0.1, i.e. it did nothing.
             Measured on Cube 2026-12-17, found by the evo worker.)
     growth  mean_i max(0, r_i(k_max)/(r_i(1)+eps) - g_max)^2   snowballing
     Persistence is allowed, only growth is penalized (brief 5.2).
  5. Their weights lambda_f, lambda_c tune themselves in after_step, like SAC's
     temperature or GECO.
     growth (signed): lambda_c <- max(0, lambda_c + eta * mean_i(g_i - g_max)).
       Negative while slots grow with room to spare, so lambda_c comes back to 0.
     floor ("leaky", default): lambda_f <- max(0, (1 - leak) * lambda_f + floor_lr * v),
       v = mean_i max(0, 1 - r_i/m), the average shortfall of the slots BELOW the floor.
       Why not signed like growth: on Cube most slots sit at 1.4-2x the floor, their
       negative terms cancelled the weak slots, and lambda_f hit 0 by step 3-4k of 64k
       while 6-30% of slots were below the floor (cube-sigreg-idm-sur-s0, 2026-12-17).
       Why the leak: a hinge alone is never negative, so lambda_f could only grow.
       With the leak it settles at floor_lr * v / leak: 0 once no slot is short, at
       most floor_lr / leak when every slot is dead. floor_lambda="signed" is the old
       rule lambda_f <- max(0, lambda_f + eta * mean_i clamp(1 - r_i/m, -1)), kept to
       reproduce runs made before the change.

What never gets gradients (CLAUDE.md hard rule): m, g_max, sigma_i, the
spread, and the lambdas. They are buffers or detached values. Only the model's
weights are pushed.

Our choices where the brief leaves room (all listed in the PR):
  - Which z gets nudged: the last context frame, i.e. "the state now".
  - spread(F_k) = sqrt(sum_d Var_batch(F_k[:, d])): the typical L2 distance of a
    prediction from the batch-mean prediction, so it has the same units as
    ||J_k[:, i]|| * sigma_i.
  - mean over sampled slots, not sum, so the loss size doesn't depend on n_slots.
  - The dream is evaluated in eval mode (no dropout, BatchNorm running stats),
    the same mode the planner uses, and in fp32 (bf16 is too coarse for small
    nudges), with PyTorch's plain "math" attention kernel (the fused ones have
    no forward-mode derivative). Train mode is restored afterwards.
  - m = "noise" mode: m = m_scale * (1-step prediction error / spread) / sqrt(D),
    tracked as a running average, never a gradient. Why the sqrt(D): the slots
    share one budget. For a roughly linear dream with independent slots (what
    SIGReg pushes toward), spread(F)^2 = sum_i (slot i's effect)^2, so
    sum_i r_i^2 ~ 1 and a typical slot has r ~ 1/sqrt(D) (0.072 for D = 192).
    Comparing one slot's effect with the WHOLE error (brief 5.5 as first
    written; ~0.25 on a trained LeWM) can never be met by all slots at once.
    Spread evenly, the error is err/sqrt(D) per slot, so the floor says: a slot
    matters if its effect is at least its equal share of the noise. With
    m_scale = 1 this is always attainable (equal effects give r = 1/sqrt(D),
    and err/spread is capped at 1, which matters only before the model has learned anything). Found by the evo worker, 2026-12-17.
  - g_max = null switches the growth term off until it is measured from the
    real simulator (brief 5.5: the dream may not be more chaotic than reality).
  - Known limit: a slot whose effect is EXACTLY zero gets no push, because
    ||x|| has no slope at x = 0. Real slots are nearly dead, not exactly, and
    those do get pushed (tests/test_sur.py::test_dead_slot_gets_pushed_up).
  - Horizons: the dream needs a real action for every step, so with clips of
    history_size + num_preds frames the longest horizon is num_preds + 1.
    Default clips (3 + 1) allow horizons {1, 2}. Longer horizons are Phase 4.
"""

from __future__ import annotations


import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .base import Forward, LossTerm


def dream(model, ctx_emb: torch.Tensor, act_emb: torch.Tensor, horizons: list[int]) -> list[torch.Tensor]:
    """Roll the predictor forward from ctx_emb (B, H, D), the same way LeWM's
    rollout does (keep the last H notes, append each guess). act_emb (B, >=H+kmax-1, D)
    holds the action embeddings starting at the first context frame.
    Returns the predicted note at each horizon in `horizons`, each (B, D)."""
    H = ctx_emb.size(1)
    seq, out = ctx_emb, {}
    for k in range(1, max(horizons) + 1):
        pred = model.predict(seq[:, -H:], act_emb[:, k - 1 : k - 1 + H])[:, -1]
        if k in horizons:
            out[k] = pred
        seq = torch.cat([seq, pred.unsqueeze(1)], dim=1)
    return [out[k] for k in horizons]


def spread(x: torch.Tensor) -> torch.Tensor:
    """Typical L2 distance of a row from the batch mean: sqrt(sum_d Var_d). (B, D) -> ()."""
    return x.var(dim=0, unbiased=False).sum().clamp_min(1e-12).sqrt()


class _EvalMode:
    """Temporarily put modules in eval mode (no dropout, frozen BatchNorm stats)."""

    def __init__(self, *mods: nn.Module):
        self.mods = [m for m in mods if m is not None]

    def __enter__(self):
        self.was = [m.training for m in self.mods]
        for m in self.mods:
            m.eval()

    def __exit__(self, *exc):
        for m, w in zip(self.mods, self.was):
            m.train(w)


class SURTerm(LossTerm):
    name = "sur"

    def __init__(
        self,
        embed_dim: int,
        horizons: list[int],
        n_slots: int = 16,
        batch_subset: int | None = 32,
        m: float | str = "noise",
        m_ema: float = 0.99,
        m_scale: float = 1.0,
        floor: str = "relative",
        floor_lambda: str = "leaky",
        floor_lr: float = 0.01,
        leak: float = 1e-3,
        detach_notes: bool = False,
        g_max: float | None = None,
        lambda_init: float = 1.0,
        lambda_lr: float = 0.01,
        eps: float = 1e-3,
        check_every: int = 0,
        seed: int = 0,
    ):
        super().__init__()
        assert min(horizons) == 1, "r_i(1) is needed for the growth ratio"
        self.D, self.horizons = embed_dim, sorted(set(horizons))
        self.n_slots, self.batch_subset = min(n_slots, embed_dim), batch_subset
        self.m_mode = "noise" if m == "noise" else "fixed"
        self.m_ema, self.eps, self.lambda_lr, self.check_every = m_ema, eps, lambda_lr, check_every
        self.m_scale = m_scale
        assert floor in ("relative", "absolute"), floor
        self.floor = floor
        assert floor_lambda in ("leaky", "signed"), floor_lambda
        self.floor_lambda, self.floor_lr, self.leak = floor_lambda, floor_lr, leak
        self.use_growth = g_max is not None and len(self.horizons) > 1

        # thresholds and knobs: buffers, so they are saved with checkpoints but are
        # never parameters (no optimizer, no gradients)
        self.register_buffer("m", torch.tensor(float("nan") if self.m_mode == "noise" else float(m)))
        self.register_buffer("g_max", torch.tensor(float(g_max) if g_max is not None else float("inf")))
        self.register_buffer("lambda_f", torch.tensor(float(lambda_init)))
        self.register_buffer("lambda_c", torch.tensor(float(lambda_init) if self.use_growth else 0.0))
        # detach_notes: SUR's gradient stops at the notes, so it can push only the predictor
        # (and action encoder) to use every slot, never the image encoder to reshape the notes
        self.detach_notes = detach_notes
        self._viol = None  # (floor signal, growth signal) from the last training forward
        self._calls = 0
        self.gen = torch.Generator().manual_seed(seed)  # own RNG: slot picks don't shift other randomness

    # ---------------------------------------------------------------- measurement
    def slot_effects(self, model, ctx_emb, act_emb, slots):
        """r[s, k] for each slot in `slots` and horizon k, plus the plain dream.
        Gradients flow into the model's weights through the JVP; sigma and the
        spread are detached."""
        B, H, D = ctx_emb.shape
        S = len(slots)
        sigma = ctx_emb[:, -1].detach().std(dim=0, unbiased=False)  # (D,)

        # one batched JVP for all S slots: replicate the batch S times, give replica s
        # the tangent sigma_i * e_i on the last context frame
        z = ctx_emb.repeat(S, 1, 1)                                  # (S*B, H, D)
        a = act_emb.repeat(S, 1, 1)
        tangent = torch.zeros_like(z)
        rows = torch.arange(S * B, device=z.device)
        cols = slots.to(z.device).repeat_interleave(B)
        tangent[rows, -1, cols] = sigma[cols]

        preds, dpreds = torch.func.jvp(lambda x: tuple(dream(model, x, a, self.horizons)), (z,), (tangent,))
        base = [p[:B] for p in preds]  # replica 0 is the un-nudged dream for the original batch
        scale = torch.stack([spread(p.detach()) for p in base])        # (K,)
        shift = torch.stack([d.view(S, B, D).norm(dim=-1).mean(dim=1) for d in dpreds], dim=1)  # (S, K)
        return shift / scale, base, scale, sigma

    def forward(self, model, fwd: Forward):
        # Validation (term in eval mode) only measures: it must not move m, the lambdas,
        # the check counter or the training slot sampler.
        train = self.training
        if train:
            self._calls += 1
        H, K = fwd.ctx_emb.size(1), max(self.horizons)
        need = H + K - 1
        if fwd.act_emb.size(1) < need:
            raise ValueError(
                f"SUR horizon {K} needs clips of >= {need} frames (history {H} + {K - 1}); "
                f"got {fwd.act_emb.size(1)}. Raise num_preds or lower sur.horizons."
            )
        B = fwd.ctx_emb.size(0)
        b = min(B, self.batch_subset or B)
        ctx = fwd.ctx_emb[:b].float()
        if self.detach_notes:
            ctx = ctx.detach()
        act = fwd.act_emb[:b, :need].float()
        gen = self.gen if train else torch.Generator().manual_seed(0)  # validation: same slots every time
        slots = torch.randperm(self.D, generator=gen)[: self.n_slots]

        dev = ctx.device.type
        # plain "math" attention: the fused flash/efficient kernels have no forward-mode derivative
        with (
            _EvalMode(model.predictor, model.pred_proj, model.action_encoder),
            torch.autocast(dev, enabled=False),
            sdpa_kernel(SDPBackend.MATH),
        ):
            r, base, scale, sigma = self.slot_effects(model, ctx, act, slots)

            # m from noise: the model's own 1-step error, in the same units (detached)
            m = self.m
            if self.m_mode == "noise":
                # one slot's equal share of the model's 1-step error (see module docstring)
                err = (base[0].detach() - fwd.tgt_emb[:b, -1].detach().float()).norm(dim=-1).mean() / scale[0]
                err = self.m_scale * err.clamp(max=1.0) / self.D**0.5  # clamp: an untrained model can be worse than chance
                if train:
                    self.m.copy_(err if torch.isnan(self.m) else self.m_ema * self.m + (1 - self.m_ema) * err)
                elif torch.isnan(self.m):
                    m = err  # validation before any training step: use this batch's error, don't store it

            gap = self.jvp_check(model, ctx, act, slots, r, scale, sigma) if train and self._check_now() else None

        r_max = r.max(dim=1).values                                     # passes if it matters at ANY horizon
        if self.floor == "relative":
            # shortfall as a FRACTION of the floor: 1 = dead slot, 0 = at or above the floor.
            # Scale-free, so the penalty keeps its strength when m is small (see docstring).
            short = 1 - r_max / torch.as_tensor(m, device=r.device).clamp_min(1e-8)
        else:
            short = m - r_max
        floor_v = short.clamp_min(0)
        loss_floor = floor_v.pow(2).mean()
        growth = r[:, -1] / (r[:, 0] + self.eps)
        if self.use_growth:
            grow_v = (growth - self.g_max).clamp_min(0)
            loss_grow = grow_v.pow(2).mean()
        else:
            grow_v = loss_grow = torch.zeros((), device=r.device)
        # signed constraint values for the lambda update: positive = violated on
        # average, negative = satisfied with room to spare (so lambda can come back down)
        grow_s = (growth.detach() - self.g_max).mean() if self.use_growth else torch.zeros(())
        if train:
            # relative: each slot counts between -1 (twice its share or more) and +1 (dead),
            # so one very strong slot cannot hide more than one dead slot
            if self.floor_lambda == "leaky":
                fs = floor_v.detach().mean()   # only slots below the floor count (see docstring)
            else:
                fs = short.detach().clamp_min(-1).mean() if self.floor == "relative" else short.detach().mean()
            self._viol = (fs, grow_s)

        logs = {
            "loss": self.lambda_f * loss_floor + self.lambda_c * loss_grow,
            "floor": loss_floor.detach(),
            "grow": loss_grow.detach(),
            "r_mean": r_max.detach().mean(),
            "r_min": r_max.detach().min(),
            "frac_below_m": (r_max.detach() < m).float().mean(),
            "growth_mean": growth.detach().mean(),
            "m": m.detach().clone(),
            "lambda_f": self.lambda_f.clone(),
            "lambda_c": self.lambda_c.clone(),
        }
        if train:
            # always present, so train.csv has the same columns every row; NaN = no check this step
            logs["jvp_gap"] = gap if gap is not None else torch.full((), float("nan"), device=r.device)
        return logs

    # ---------------------------------------------------------------- sanity check (brief 5.1)
    def _check_now(self) -> bool:
        return self.check_every > 0 and self._calls % self.check_every == 0

    @torch.no_grad()
    def jvp_check(self, model, ctx, act, slots, r, scale, sigma) -> torch.Tensor:
        """Actually run the nudged dream (z + sigma_i e_i) and compare with the JVP.
        Returns the mean relative gap |r_real - r_jvp| / r_jvp."""
        base = dream(model, ctx, act, self.horizons)
        real = []
        for i in slots.tolist():
            z = ctx.clone()
            z[:, -1, i] += sigma[i]
            nudged = dream(model, z, act, self.horizons)
            real.append(torch.stack([(n - p).norm(dim=-1).mean() for n, p in zip(nudged, base)]))
        r_real = torch.stack(real) / scale
        return ((r_real - r.detach()).abs() / r.detach().clamp_min(1e-8)).mean()

    # ---------------------------------------------------------------- self-tuning knobs (brief 5.4)
    @torch.no_grad()
    def after_step(self, step: int) -> None:
        if self._viol is None:
            return
        fv, gv = self._viol
        if self.floor_lambda == "leaky":
            self.lambda_f.copy_(((1 - self.leak) * self.lambda_f + self.floor_lr * fv).clamp_min(0))
        else:
            self.lambda_f.copy_((self.lambda_f + self.lambda_lr * fv).clamp_min(0))
        if self.use_growth:
            self.lambda_c.copy_((self.lambda_c + self.lambda_lr * gv).clamp_min(0))


def build_sur(cfg: DictConfig) -> list[LossTerm]:
    """sur.enabled=false -> no term. Otherwise one SURTerm from cfg.sur."""
    s = cfg.get("sur")
    if s is None or not s.get("enabled", False):
        return []
    g_max = s.get("g_max")
    return [
        SURTerm(
            embed_dim=cfg.embed_dim,
            horizons=list(s.horizons),
            n_slots=s.n_slots,
            batch_subset=s.get("batch_subset"),
            m=s.m,
            m_ema=s.m_ema,
            m_scale=s.get("m_scale", 1.0),
            floor=s.get("floor", "relative"),
            floor_lambda=s.get("floor_lambda", "leaky"),
            floor_lr=s.get("floor_lr", 0.01),
            leak=s.get("leak", 1e-3),
            detach_notes=s.get("detach_notes", False),
            g_max=None if g_max is None else float(g_max),
            lambda_init=s.lambda_init,
            lambda_lr=s.lambda_lr,
            eps=s.eps,
            check_every=s.check_every,
            seed=cfg.seed,
        )
    ]


__all__ = ["SURTerm", "build_sur", "dream", "spread"]
