"""Evo: grounded per-slot fitness, selection and reset (the "evolution version" of SUR).

The idea in plain words: SUR asks "does this slot move the model's OWN next
note?", so the model marks its own homework. Evo asks an outside judge. The
judge is the IDM head (aux.py), trained to guess the action the robot REALLY took
from two consecutive notes. Then the three ingredients of evolution:

  1. Fitness.   Nudge slot i by one typical amount, sigma_i. How far does the
                judge's guess of the real action move?
                  f_i = max over {z_t, z_{t+1}} of ||d a_hat / d z_i|| * sigma_i / spread(a)
                Unitless, like SUR's r_i. The two notes are nudged SEPARATELY: a slot
                that carries the action usually does so through its change,
                z_{t+1} - z_t, and nudging both notes together would cancel out
                and make the best slots look useless.
  2. Selection. Keep a running average of f_i. A slot is unfit if the average
                stays below a threshold for `patience` steps in a row.
  3. Variation. An unfit slot is reborn (ReDo, arXiv 2302.12902, does this for
                neurons in model-free RL): new random weights write it, the
                weights that read it start at zero, and their AdamW memory is wiped.

The threshold is MEASURED, never learned (CLAUDE.md hard rule):
    threshold = noise_frac * (judge's error / spread(a)) / sqrt(D)
  Split the judge's leftover error evenly over the D slots (variances add, hence
  the square root). A slot that moves the guess by less than noise_frac of its
  share can't be told apart from the judge's noise.
  noise_frac = 0.5 comes from a simulation: an IDM head on 192 slots of which 40
  carry the action. See the README decision log, 2026-12-17.
  SUR's floor uses the same equal share with m_scale = 1.0. Evo is stricter about
  calling a slot useless because SUR only nudges a weak slot, while evo erases it.
  On real Two-Room notes 1.0 would condemn 165 of 192 slots; 0.5 condemns 66.

The judge must be competent first. An untrained head ignores EVERY slot, so all
of them would look unfit. Patience only counts while the head explains at least
`min_skill` of the action variance (R^2).

Fitness is a measurement, not a loss: this term's loss is exactly 0. If fitness had
a gradient, the judge could raise it by overreacting to junk slots.

What a reset of slot i touches (`slot_entries`):
  write z_i   row i of the projector's last Linear: new random weights, scaled on
              the current batch so the reborn slot has mean 0 and a typical std.
              That keeps SIGReg's picture (every slot ~ N(0, 1)) intact. BatchNorm
              sits before this layer, so its statistics don't change.
  read z_i    zeroed: the IDM head's input columns i and D + i, and the predictor's
              input column i. LeWM's predictor has NO input layer when input_dim ==
              hidden_dim (the default): slot i IS channel i of the residual stream.
              There we zero column i of the first block's two readers (attention
              and MLP). Later blocks also use channel i as their own scratch space,
              and zeroing it there did more damage in our test.
  guess z_i   row i of pred_proj's last Linear: zeroed, i.e. "guess the average",
              because the old guess is about a slot that no longer exists.
  EMA target  if there is one, its copy of the written row is synced.

The dream veto (dream_veto=true): the judge only knows about ACTIONS, so a slot that
holds something real but unrelated to them (a resting cube) looks unfit. With the
veto, an unfit slot is reset only if the dream doesn't use it either. Use is SUR's
own measurement, r_i at horizon 1, taken on the current batch just before a reset:
    spared if r_i >= veto_frac * min(prediction error / spread, 1) / sqrt(D)
  i.e. a fraction of SUR's floor. veto_frac = 0.5, below SUR's 1.0, because a
  wrongly spared slot costs little and a wrongly erased one costs a lot. A spared
  slot starts its patience again, so it is re-examined later, not exempt forever.
  SUR's floor pushes EVERY slot to be used by the dream, so together with the veto
  it tends to block all resets. Use the veto without the floor (sur off, or sur.m=0).

Detached judge (detach_judge=true, run name "-evodj"): evo brings its OWN judge, an
IDM head of the same shape trained on stop-gradient notes. Its loss trains the head
only; the encoder never sees a gradient from it. So it works with aux_loss=none
(plain SIGReg), and it asks the cleaner question: does selection (reset the slots the
judge finds useless) do what IDM's gradient does? With aux_loss=idm the encoder is
already pushed toward the action, and on Cube and Two-Room no slot stayed unfit
(README, 2026-12-17). In this mode the term's loss is the judge's own training loss,
not 0; fitness itself is still a measurement with no gradient.

Known limits:
  - Without the veto, real but action-unrelated slots can be erased (see above).
    With it, junk the dream happens to use is kept: the veto is the model's own opinion.
  - AdamW's step counter is shared by a whole weight matrix, so it can't be reset
    for one row. Reborn entries take steps of up to ~6x the normal size for the
    first few dozen updates (fresh averages without fresh bias correction).
"""

from __future__ import annotations

import warnings

import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .base import Forward, LossTerm, StepContext
from .sur import SURTerm, _EvalMode, spread

Entry = tuple[nn.Parameter, tuple]  # (weight matrix or bias, index of the slot's entries in it)


def _last_linear(mlp: nn.Module, D: int, what: str) -> nn.Linear:
    last = mlp.net[-1] if hasattr(mlp, "net") else None
    if not isinstance(last, nn.Linear) or last.out_features != D:
        raise ValueError(f"evo needs {what} to end in a Linear with {D} outputs (LeWM's module.MLP)")
    return last


def slot_entries(model: nn.Module, head: nn.Module, i: int, D: int) -> dict[str, list[Entry]]:
    """Every weight entry that belongs to slot i, grouped by role: write / read / guess."""
    row, col = (i,), (slice(None), i)
    proj = _last_linear(model.projector, D, "model.projector")
    guess = _last_linear(model.pred_proj, D, "model.pred_proj")
    tr = model.predictor.transformer
    if isinstance(tr.input_proj, nn.Linear):
        readers = [tr.input_proj.weight]
    else:  # Identity: the first block reads the slot straight from the residual stream
        block = tr.layers[0]
        readers = [block.attn.to_qkv.weight, block.mlp.net[1].weight]
    judge = head.net[0].weight
    return {
        "write": [(proj.weight, row), (proj.bias, row)],
        "read": [(w, col) for w in readers] + [(judge, col), (judge, (slice(None), D + i))],
        "guess": [(guess.weight, row), (guess.bias, row)],
    }


def clear_optimizer_state(opt: torch.optim.Optimizer, entries: list[Entry]) -> None:
    """Zero AdamW's running averages for exactly these entries."""
    for p, idx in entries:
        for name, s in opt.state.get(p, {}).items():
            if torch.is_tensor(s) and s.shape == p.shape:  # skips the scalar `step`
                s[idx] = 0


class EvoTerm(LossTerm):
    name = "evo"

    def __init__(
        self,
        embed_dim: int,
        total_steps: int,
        n_slots: int | None = 16,
        batch_subset: int | None = 32,
        fitness_ema: float = 0.9,
        noise_frac: float = 0.5,
        min_skill: float = 0.2,
        patience: int = 2000,
        interval: int = 500,
        max_resets: int = 2,
        cooldown: int = 5000,
        stop_frac: float = 0.7,
        dream_veto: bool = False,
        veto_frac: float = 0.5,
        detach_judge: bool = False,
        action_dim: int | None = None,
        judge_hidden: int = 256,
        seed: int = 0,
    ):
        super().__init__()
        self.D = embed_dim
        self.n_slots = min(n_slots or embed_dim, embed_dim)
        self.batch_subset, self.fitness_ema = batch_subset, fitness_ema
        self.noise_frac, self.min_skill = noise_frac, min_skill
        self.patience, self.interval = patience, interval
        self.max_resets, self.cooldown = max_resets, cooldown
        self.last_reset_step = int(stop_frac * total_steps)
        self.dream_veto, self.veto_frac = dream_veto, veto_frac
        self.detach_judge = detach_judge
        if detach_judge:
            if action_dim is None:
                raise ValueError("detach_judge needs action_dim (the packed action size)")
            from .aux import IDMHead  # evo's own judge: same shape as the IDM term's head
            # own RNG for its init: drawing from the global stream would shift SIGReg's random
            # projections, so the arm would differ from plain SIGReg before evo did anything
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 7919)
                self.judge = IDMHead(embed_dim, action_dim, judge_hidden)

        # all selection state is buffers: saved with checkpoints, never trained
        D = embed_dim
        self.register_buffer("fitness", torch.full((D,), float("nan")))     # running f_i; NaN = not measured yet
        self.register_buffer("judge_err", torch.tensor(float("nan")))       # running error / spread(a)
        self.register_buffer("threshold", torch.tensor(float("nan")))
        self.register_buffer("unfit_steps", torch.zeros(D, dtype=torch.long))    # steps in a row below threshold
        self.register_buffer("cooldown_left", torch.zeros(D, dtype=torch.long))
        self.register_buffer("resets", torch.zeros(D, dtype=torch.long))         # times each slot was reborn
        self.register_buffer("spared", torch.zeros(D, dtype=torch.long))         # times the dream veto saved it
        self.gen = torch.Generator().manual_seed(seed)  # own RNG: doesn't shift other randomness

    # ---------------------------------------------------------------- 1. fitness
    def _judge(self, fwd: Forward | None = None, terms: dict | None = None) -> nn.Module:
        if self.detach_judge:
            return self.judge
        idm = (fwd.terms if fwd is not None else terms).get("idm")
        if idm is None:
            raise ValueError("evo needs the IDM head as its judge: set aux_loss=idm")
        return idm.head

    @torch.no_grad()
    def slot_fitness(self, head, z_t, z_next, action, slots):
        """f_i for each slot in `slots`, and the judge's error / spread(a).
        z_t, z_next: (N, D); action: (N, A), the real action between them."""
        N, D, S = z_t.size(0), self.D, len(slots)
        slots = slots.to(z_t.device)
        x = torch.cat([z_t, z_next], dim=-1)                                # (N, 2D), the head's input
        sigma = torch.cat([z_t, z_next]).std(dim=0, unbiased=False)         # (D,)

        # one batched JVP: S nudges of z_t, then the same S slots in z_next
        cols = torch.cat([slots, slots + D]).repeat_interleave(N)           # (2S*N,)
        tangent = torch.zeros(2 * S * N, 2 * D, device=x.device)
        tangent[torch.arange(len(cols), device=x.device), cols] = sigma[cols % D]
        guess, shift = torch.func.jvp(head.net, (x.repeat(2 * S, 1),), (tangent,))

        scale = spread(action)
        f = shift.view(2, S, N, -1).norm(dim=-1).mean(dim=-1).amax(dim=0) / scale  # (S,)
        err = (guess[:N] - action).pow(2).sum(dim=-1).mean().sqrt() / scale
        return f, err

    def isolated_params(self) -> list[nn.Parameter]:
        # the detached judge must not even rescale the model's step through the shared clip
        return list(self.judge.parameters()) if self.detach_judge else []

    def judge_loss(self, fwd: Forward) -> torch.Tensor:
        """The detached judge's own training loss: the IDM encoder term on stop-gradient notes,
        mean squared error on the z-scored action (same scale as idm/enc_loss, ~1 - R^2)."""
        emb, act = fwd.emb.detach(), fwd.action.float()
        guess = self.judge(emb[:, :-1], emb[:, 1:])
        return torch.nn.functional.mse_loss(guess.float(), act[:, : emb.size(1) - 1])

    def forward(self, model, fwd: Forward):
        head = self._judge(fwd)
        loss = self.judge_loss(fwd) if self.detach_judge else fwd.emb.new_zeros(())
        if self.training:  # validation only reports; it must not steer selection
            b = min(fwd.emb.size(0), self.batch_subset or fwd.emb.size(0))
            emb = fwd.emb[:b].detach().float()
            act = fwd.action[:b, : emb.size(1) - 1].detach().float()
            slots = torch.randperm(self.D, generator=self.gen)[: self.n_slots]
            with _EvalMode(head), torch.autocast(emb.device.type, enabled=False):
                f, err = self.slot_fitness(
                    head, emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1), act.flatten(0, 1), slots
                )
            self._update(slots.to(f.device), f, err)
        logs = {"loss": loss, **self._logs()}
        if self.detach_judge:
            logs["judge_loss"] = loss.detach()
        return logs

    # ---------------------------------------------------------------- 2. selection
    def skill(self) -> torch.Tensor:
        """Fraction of the action variance the judge explains (R^2, running)."""
        return 1 - self.judge_err.pow(2)

    @torch.no_grad()
    def _update(self, slots, f, err) -> None:
        e = self.fitness_ema
        mix = lambda old, new: torch.where(torch.isnan(old), new, e * old + (1 - e) * new)  # noqa: E731
        self.fitness[slots] = mix(self.fitness[slots], f)
        self.judge_err.copy_(mix(self.judge_err, err))
        self.threshold.copy_(self.noise_frac * self.judge_err / self.D**0.5)

        # NaN < x is False, so a slot that was never measured is never unfit
        unfit = (self.fitness < self.threshold) & (self.cooldown_left == 0) & (self.skill() >= self.min_skill)
        self.unfit_steps.copy_(torch.where(unfit, self.unfit_steps + 1, 0))
        self.cooldown_left.sub_(1).clamp_min_(0)

    def condemned(self) -> list[int]:
        """Every slot that is out of patience, least fit first."""
        out = (self.unfit_steps >= self.patience).nonzero().flatten()
        return out[self.fitness[out].argsort()].tolist()

    def _logs(self) -> dict:
        known = ~torch.isnan(self.fitness)
        fit = self.fitness[known]
        nan = self.judge_err.new_tensor(float("nan"))
        return {
            "fit_mean": fit.mean() if len(fit) else nan,
            "fit_min": fit.min() if len(fit) else nan,
            "threshold": self.threshold.clone(),
            "judge_skill": self.skill(),
            "frac_below": (fit < self.threshold).float().mean() if len(fit) else nan,
            "max_unfit_steps": self.unfit_steps.max().float(),
            "n_resets": self.resets.sum().float(),
            "n_spared": self.spared.sum().float(),
        }

    # ---------------------------------------------------------------- 3. variation
    @torch.no_grad()
    def edit_weights(self, ctx: StepContext) -> list[dict]:
        if not self.max_resets or ctx.step % self.interval or ctx.step > self.last_reset_step:
            return []  # max_resets=0: measure only (scripts/slot_census.py reads the result)
        condemned = self.condemned()
        if not condemned:
            return []
        head = self._judge(terms=ctx.terms)
        hidden = self._projector_hidden(ctx)
        z = _last_linear(ctx.model.projector, self.D, "model.projector")(hidden)
        typical_std = z.std(dim=0).median()

        # Decide first, then operate: every veto is judged on the model before this round's resets
        verdicts = self._verdicts(ctx, z, condemned)
        events = []
        for i, spare, use, bar in verdicts:
            events.append({"slot": i, "action": "spared" if spare else "reset",
                           "fitness": self.fitness[i].item(), "threshold": self.threshold.item(),
                           "judge_skill": self.skill().item(), "unfit_steps": self.unfit_steps[i].item(),
                           "dream_use": use, "dream_bar": bar,
                           "times_reset": self.resets[i].item() + (not spare)})
            self.unfit_steps[i] = 0
            if spare:
                self.spared[i] += 1
                continue
            self._rebirth(ctx, head, i, hidden, typical_std)
            self.fitness[i] = float("nan")
            self.cooldown_left[i] = self.cooldown
            self.resets[i] += 1
        return events

    def _verdicts(self, ctx: StepContext, z, condemned) -> list[tuple]:
        """(slot, spared?, dream use, bar) for condemned slots, least fit first, until
        max_resets of them are to be reset. Slots after that wait for the next round."""
        nan = float("nan")
        if not self.dream_veto:
            return [(i, False, nan, nan) for i in condemned[: self.max_resets]]
        out, n_reset = [], 0
        for k in range(0, len(condemned), 8):  # a few at a time: usually the first batch is enough
            chunk = condemned[k : k + 8]
            use, bar = self.dream_use(ctx, z, torch.tensor(chunk))
            for i, r in zip(chunk, use.tolist()):
                if n_reset == self.max_resets:
                    return out
                spare = r >= bar
                n_reset += not spare
                out.append((i, spare, r, bar))
        return out

    @torch.no_grad()
    def dream_use(self, ctx: StepContext, z, slots) -> tuple[torch.Tensor, float]:
        """SUR's r_i (horizon 1) for `slots` on the current batch, and the veto bar.
        z: this batch's notes, flattened to (B*T, D)."""
        m = ctx.model
        act = torch.nan_to_num(ctx.batch["action"][: self.batch_subset].float(), 0.0)
        B, T = act.shape[:2]
        z, H = z.view(B, T, self.D), T - 1  # the IDM judge already requires num_preds == 1
        with (
            _EvalMode(m.predictor, m.pred_proj, m.action_encoder),
            torch.autocast(z.device.type, enabled=False),
            sdpa_kernel(SDPBackend.MATH),
        ):
            r, base, scale, _ = SURTerm(self.D, [1]).slot_effects(m, z[:, :H], m.action_encoder(act), slots)
        err = (base[0] - z[:, H]).norm(dim=-1).mean() / scale[0]
        return r[:, 0], (self.veto_frac * err.clamp(max=1.0) / self.D**0.5).item()

    def _projector_hidden(self, ctx: StepContext) -> torch.Tensor:
        """What the projector's last layer sees on (part of) the current batch, (N, hidden)."""
        m, px = ctx.model, ctx.batch["pixels"][: self.batch_subset]
        with _EvalMode(m.encoder, m.projector), torch.autocast(px.device.type, enabled=False):
            cls = m.encoder(px.float().flatten(0, 1), interpolate_pos_encoding=True).last_hidden_state[:, 0]
            return m.projector.net[:-1](cls)

    def _rebirth(self, ctx: StepContext, head, i: int, hidden, std) -> None:
        entries = slot_entries(ctx.model, head, i, self.D)
        for p, idx in entries["read"] + entries["guess"]:
            p[idx] = 0

        (W, row), (bias, _) = entries["write"]
        w = torch.randn(W.size(1), generator=self.gen).to(W)
        raw = hidden @ w
        w = w * std / raw.std().clamp_min(1e-6)
        W[row] = w
        bias[row] = -(hidden @ w).mean()

        clear_optimizer_state(ctx.opt, [e for group in entries.values() for e in group])
        if ctx.ema is not None:  # the target copy must describe the same new slot
            tgt = _last_linear(ctx.ema.projector, self.D, "the EMA projector")
            tgt.weight[row], tgt.bias[row] = W[row], bias[row]


def build_evo(cfg: DictConfig, total_steps: int, action_dim: int | None = None) -> list[LossTerm]:
    """evo.enabled=false -> no term. Otherwise one EvoTerm from cfg.evo.
    action_dim: the packed action size, needed for the detached judge."""
    e = cfg.get("evo")
    if e is None or not e.get("enabled", False):
        return []
    if e.get("detach_judge"):
        if cfg.num_preds != 1:
            raise ValueError("evo's judge assumes num_preds == 1 (one action chunk between z_t and z_{t+1})")
    elif cfg.aux_loss != "idm":
        raise ValueError(f"evo.enabled=true needs aux_loss=idm (the IDM head is the judge), got {cfg.aux_loss!r}")
    s = cfg.get("sur")
    if e.get("dream_veto") and s is not None and s.get("enabled") and s.m != 0:
        warnings.warn("evo.dream_veto with SUR's floor on: the floor makes the dream use every slot, so the "
                      "veto may block all resets. Set sur.m=0 (keeps the growth ceiling) or sur.enabled=false.")
    kw = {k: v for k, v in e.items() if k != "enabled"}
    if kw.get("detach_judge"):
        kw.update(action_dim=action_dim, judge_hidden=cfg.idm.hidden)
    return [EvoTerm(cfg.embed_dim, total_steps, seed=cfg.seed, **kw)]


__all__ = ["EvoTerm", "build_evo", "slot_entries", "clear_optimizer_state"]
