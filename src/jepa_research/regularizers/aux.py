"""The `aux_loss` switch: extra jobs the notes must support.

  none  nothing extra.
  idm   inverse dynamics (Strohm et al. 2026, arXiv 2610.03137, "LeWM+I").
        A small head must guess the action from two consecutive notes. It can
        only succeed if the notes contain whatever the action changed, so this
        pushes small, action-driven details (gripper, cube) into the notes.

IDM, two terms (their Eqs. 2-4), both weighted 1 in the paper:
  encoder term    alpha_inv * || h(z_t, z_{t+1}) - a_t ||^2
                  on every consecutive pair of real notes in the clip (3 pairs for 4 frames)
  predictor term  alpha_pid * || h(sg(z_t), zhat_{t+1}) - a_t ||^2
                  at the last context position only; sg = no gradient into z_t,
                  zhat_{t+1} is the predictor's guess (gradient flows into the predictor)

From the paper: head 2D -> 256 -> 256 -> A (3 linear layers), target = the
frameskip-packed action chunk.
Not stated in the paper, so these are OUR choices: GELU activations, no
normalization layers, LeWM's z-scored actions as the target, and mean (not sum)
squared error, the same reduction as LeWM's prediction loss.

Alignment: a_t = action[:, t] is the action chunk taken between frame t and
frame t+1, the same pairing LeWM's predictor uses (it sees emb[:, t] with
act_emb[:, t] and predicts emb[:, t+1]).

  idm with idm.shuffle_actions=true (ours; a control, run name -idmshuf):
        the same head and both terms, but every clip's target is the action of
        ANOTHER clip in the batch (the next clip: a cyclic shift by one, a
        derangement for any batch of 2+ clips; the batch order is already
        random, so the pairing is too). The targets keep the real action
        distribution but carry no information about these frames. Any gain left
        is the "extra head" effect (more gradient, a second job for the notes),
        not action information. Strohm et al. ran this control (0.002 vs 0.348).
        No RNG is drawn, so everything else in the run is unchanged.

  bc    behaviour cloning (ours; a control for idm, design docs/ideas/I13-streams.md).
        A head guesses a_t from z_t ALONE, one frame's note, no next frame.
        Why: on expert data the action is nearly a function of the current state
        (the expert always does "the right thing" from there), so an inverse model
        can score well without linking two frames; it can reduce to imitation
        (ACRO, Lemma B.1). If sigreg+bc matches sigreg+idm on the rotation probe,
        IDM's gain is not about what changed between frames.

BC, one term: alpha * || g(z_t) - a_t ||^2 on z_0 .. z_{T-2}, the same frames and
targets as IDM's encoder term, so the two differ only in whether z_{t+1} is seen.
Same head as IDM (3 linear layers, width 256, GELU, mean squared error on the
z-scored action chunk) with input width D instead of 2D, and the same weight as
alpha_inv. IDM's predictor term has no BC counterpart (BC never looks at a
predicted note), so a bc run has no gradient into the predictor from the head.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

from .base import Forward, LossTerm

CHOICES = ("none", "idm", "bc")


class IDMHead(nn.Module):
    def __init__(self, embed_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_next], dim=-1))


class IDMTerm(LossTerm):
    name = "idm"

    def __init__(self, embed_dim: int, action_dim: int, hidden: int, alpha_inv: float, alpha_pid: float,
                 shuffle_actions: bool = False):
        super().__init__()
        self.head = IDMHead(embed_dim, action_dim, hidden)
        self.alpha_inv, self.alpha_pid = alpha_inv, alpha_pid
        self.shuffle_actions = shuffle_actions

    def forward(self, model, fwd: Forward):
        emb, act = fwd.emb, fwd.action.float()
        T, H = emb.size(1), fwd.ctx_emb.size(1)
        if self.shuffle_actions:
            if act.size(0) < 2:
                raise ValueError("idm.shuffle_actions needs at least 2 clips per batch")
            act = act.roll(1, dims=0)  # clip b's target = clip b-1's actions: no clip keeps its own

        # encoder term: all consecutive pairs of real notes
        guess = self.head(emb[:, :-1], emb[:, 1:])          # (B, T-1, A)
        enc = F.mse_loss(guess.float(), act[:, : T - 1])

        # predictor term: last context position, gradient blocked into z_t
        guess_p = self.head(emb[:, H - 1].detach(), fwd.pred_emb[:, -1])
        pid = F.mse_loss(guess_p.float(), act[:, H - 1])

        loss = self.alpha_inv * enc + self.alpha_pid * pid
        return {"loss": loss, "enc_loss": enc.detach(), "pred_loss": pid.detach()}


class BCHead(nn.Module):
    """IDMHead's shape on one note: D -> hidden -> hidden -> A."""

    def __init__(self, embed_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        return self.net(z_t)


class BCTerm(LossTerm):
    name = "bc"

    def __init__(self, embed_dim: int, action_dim: int, hidden: int, alpha: float):
        super().__init__()
        self.head = BCHead(embed_dim, action_dim, hidden)
        self.alpha = alpha

    def forward(self, model, fwd: Forward):
        emb, act = fwd.emb, fwd.action.float()
        T = emb.size(1)
        guess = self.head(emb[:, :-1])                       # (B, T-1, A): z_t alone
        enc = F.mse_loss(guess.float(), act[:, : T - 1])
        return {"loss": self.alpha * enc, "enc_loss": enc.detach()}


def build_aux(cfg: DictConfig, action_dim_packed: int) -> list[LossTerm]:
    choice = cfg.aux_loss
    if choice not in CHOICES:
        raise ValueError(f"aux_loss must be one of {CHOICES}, got {choice!r}")
    if choice == "idm":
        if cfg.num_preds != 1:
            raise ValueError("idm assumes num_preds == 1 (one action chunk between z_t and zhat_{t+1})")
        i = cfg.idm
        return [IDMTerm(cfg.embed_dim, action_dim_packed, i.hidden, i.alpha_inv, i.alpha_pid,
                        bool(i.get("shuffle_actions", False)))]
    if choice == "bc":
        b = cfg.bc
        return [BCTerm(cfg.embed_dim, action_dim_packed, b.hidden, b.alpha)]
    return []
