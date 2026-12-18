"""I17 loss terms: the body block (streams.body, run name -body) and the contact head (-cgate).

Design and why: docs/ideas/I17-body-and-contact.md. Targets: jepa_research/body.py.

body  (A) a reserved block [lo, hi) of the note (default [-72, -48] = dims 120..143 of 192,
      next to prog's and slow's defaults) that must hold the robot's OWN body state. Two heads
      read the block alone:
        forward model  MLP([b_t, a_t]) -> body_{t+1}   on every consecutive pair of real frames
                       (b_t = the block of note t, a_t = the packed action chunk between t and t+1,
                       the same pairing as the predictor and IDM). "Where will my hand be after
                       this command" is only answerable if the block holds where the hand is now.
        readout        Linear(b_t) -> body_t        on every real frame, weight readout_frac
                       (smaller): keeps the state itself linearly readable from the block.
      loss = weight * (fwd_mse + readout_frac * readout_mse), targets standardised (~1 = knows
      nothing). Gradient reaches the encoder only through the block's dims (the heads see
      nothing else), so the rest of the note is left to the prediction loss and SIGReg: this
      is what should keep body supervision from crowding the cube out of the note
      (2610.01224 saw that with whole-note heads). The raw action is the head's input, not
      the action encoder's output, so this term never trains the action encoder.

cgate (B) ContactTerm: BCE between the gated model's contact head (contact_gate.GatedJEPA)
      and the recorded gripper contact during the step from frame t to t+1, taken as
      max(contact_t, contact_{t+1}) (touching at either end of the step; frames are 5 env
      steps apart, so a touch in between can be missed: logged as a known limit). On the
      predictor's context positions, the same positions the gate acts on in training.
      Logs the gate's mean, how often it is shut (g < 0.5), and its correlation with contact.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..body import N_FEATURES
from ..metrics.rank import effective_rank
from .base import Forward, LossTerm


def _need(fwd: Forward, key: str, who: str) -> torch.Tensor:
    if key not in fwd.extra:
        raise ValueError(f"{who} needs the body targets (`{key}`) in every batch: proprio_* columns, "
                         "added by jepa_research.body when the switch is on")
    return fwd.extra[key]


def _rest(z: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    return torch.cat([z[..., :lo], z[..., hi:]], dim=-1)


class BodyTerm(LossTerm):
    name = "body"

    def __init__(self, lo: int, hi: int, action_dim: int, weight: float, readout_frac: float, hidden: int):
        super().__init__()
        self.lo, self.hi, self.weight, self.readout_frac = lo, hi, weight, readout_frac
        k = hi - lo
        self.fwd_head = nn.Sequential(nn.Linear(k + action_dim, hidden), nn.GELU(), nn.Linear(hidden, N_FEATURES))
        self.readout = nn.Linear(k, N_FEATURES)

    def forward(self, model, fwd: Forward):
        body = _need(fwd, "body", "streams.body").float()            # (B, T, 7) standardised
        b = fwd.emb[..., self.lo : self.hi].float()                   # (B, T, k)
        T = b.size(1)
        act = fwd.action.float()[:, : T - 1]
        guess = self.fwd_head(torch.cat([b[:, :-1], act], dim=-1))    # (B, T-1, 7): body at t+1
        fwd_mse = F.mse_loss(guess, body[:, 1:T])
        ro = F.mse_loss(self.readout(b), body[:, :T])
        loss = self.weight * (fwd_mse + self.readout_frac * ro)
        with torch.no_grad():
            per = (guess - body[:, 1:T]).pow(2).mean(dim=(0, 1))       # (7,) per feature
            stay = F.mse_loss(body[:, :T - 1], body[:, 1:T])          # baseline: "the body doesn't move"
        out = {"loss": loss, "fwd_mse": fwd_mse.detach(), "readout_mse": ro.detach(), "stay_mse": stay}
        for group, sl in (("pos", slice(0, 3)), ("yaw", slice(3, 5)), ("open", slice(5, 6)), ("contact", slice(6, 7))):
            out[f"fwd_mse_{group}"] = per[sl].mean()
        return out

    def rank_logs(self, z: torch.Tensor) -> dict[str, float]:
        return {"eff_rank": effective_rank(z[:, self.lo : self.hi]),
                "rest_eff_rank": effective_rank(_rest(z, self.lo, self.hi))}


class ContactTerm(LossTerm):
    name = "cgate"

    def __init__(self, weight: float):
        super().__init__()
        self.weight = weight

    def forward(self, model, fwd: Forward):
        if not hasattr(model, "contact_logit"):
            raise ValueError("predictor.contact_gate needs the gated model (contact_gate.GatedJEPA)")
        contact = _need(fwd, "contact", "predictor.contact_gate").float()   # (B, T)
        H = fwd.ctx_emb.size(1)
        target = torch.maximum(contact[:, :H], contact[:, 1 : H + 1])     # touching during step t -> t+1
        logit = model.contact_logit(fwd.ctx_emb, fwd.ctx_act).float()      # (B, H)
        bce = F.binary_cross_entropy_with_logits(logit, target)
        with torch.no_grad():
            g = torch.sigmoid(logit).flatten()
            t = target.flatten()
            gc, tc = g - g.mean(), t - t.mean()
            corr = (gc * tc).sum() / (gc.norm() * tc.norm()).clamp_min(1e-8)
        return {"loss": self.weight * bce, "bce": bce.detach(), "gate_mean": g.mean(),
                "gate_shut": (g < 0.5).float().mean(), "contact_rate": (t > 0.5).float().mean(),
                "gate_contact_corr": corr}


def build_body(cfg, action_dim_packed: int) -> list[LossTerm]:
    from .streams import resolve_range

    b = (cfg.get("streams") or {}).get("body")
    if not (b is not None and b.enabled):
        return []
    lo, hi = resolve_range(b.range, cfg.embed_dim)
    return [BodyTerm(lo, hi, action_dim_packed, float(b.weight), float(b.readout_frac), int(b.hidden))]


def build_contact(cfg) -> list[LossTerm]:
    from ..contact_gate import gate_cfg

    g = gate_cfg(cfg)
    return [] if g is None else [ContactTerm(float(g.bce_weight))]
