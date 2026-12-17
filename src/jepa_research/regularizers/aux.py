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
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

from .base import Forward, LossTerm

CHOICES = ("none", "idm")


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

    def __init__(self, embed_dim: int, action_dim: int, hidden: int, alpha_inv: float, alpha_pid: float):
        super().__init__()
        self.head = IDMHead(embed_dim, action_dim, hidden)
        self.alpha_inv, self.alpha_pid = alpha_inv, alpha_pid

    def forward(self, model, fwd: Forward):
        emb, act = fwd.emb, fwd.action.float()
        T, H = emb.size(1), fwd.ctx_emb.size(1)

        # encoder term: all consecutive pairs of real notes
        guess = self.head(emb[:, :-1], emb[:, 1:])          # (B, T-1, A)
        enc = F.mse_loss(guess.float(), act[:, : T - 1])

        # predictor term: last context position, gradient blocked into z_t
        guess_p = self.head(emb[:, H - 1].detach(), fwd.pred_emb[:, -1])
        pid = F.mse_loss(guess_p.float(), act[:, H - 1])

        loss = self.alpha_inv * enc + self.alpha_pid * pid
        return {"loss": loss, "enc_loss": enc.detach(), "pred_loss": pid.detach()}


def build_aux(cfg: DictConfig, action_dim_packed: int) -> list[LossTerm]:
    choice = cfg.aux_loss
    if choice not in CHOICES:
        raise ValueError(f"aux_loss must be one of {CHOICES}, got {choice!r}")
    if choice == "idm":
        if cfg.num_preds != 1:
            raise ValueError("idm assumes num_preds == 1 (one action chunk between z_t and zhat_{t+1})")
        i = cfg.idm
        return [IDMTerm(cfg.embed_dim, action_dim_packed, i.hidden, i.alpha_inv, i.alpha_pid)]
    return []
