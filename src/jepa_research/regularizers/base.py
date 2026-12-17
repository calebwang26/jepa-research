"""The plug-in point for every extra loss term (anti-collapse, IDM, and later SUR).

The training loop computes the base JEPA forward pass once and packs what it
computed into a `Forward` record. Each `LossTerm` reads that record and returns
its (already weighted) loss. The loop adds them up.

Why a fixed interface: SUR (Phase 3) will be one more LossTerm. It needs the
predictor and the actions to run a JVP, so it gets the whole `model` plus every
intermediate tensor, and it must not need any change to the loop itself.

Rules a LossTerm follows:
  - forward(model, fwd) returns a dict with "loss" (a scalar tensor, weight
    already applied) plus any scalars worth logging. Log keys get the term's
    name as a prefix in the CSV, e.g. "idm/enc_loss".
  - Its own nn.Parameters (e.g. the IDM head) are trained with the model: the
    loop hands `term.parameters()` to the optimizer.
  - Anything that must never get gradients (SUR's thresholds m and g_max)
    should be a buffer or a plain float, not an nn.Parameter.
  - after_step(step) runs after each optimizer step, outside autograd, e.g.
    for SUR's Lagrange multiplier updates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class Forward:
    """Everything one JEPA forward pass computed. Shapes: B batch, T clip length
    (history_size + num_preds), H history_size, D embed_dim, A packed action."""

    emb: torch.Tensor       # (B, T, D)  encoder notes z for every frame of the clip
    act_emb: torch.Tensor   # (B, T, D)  action encoder output
    action: torch.Tensor    # (B, T, A)  normalized, frameskip-packed actions (NaN -> 0)
    ctx_emb: torch.Tensor   # (B, H, D)  notes the predictor sees
    ctx_act: torch.Tensor   # (B, H, D)  actions the predictor sees
    pred_emb: torch.Tensor  # (B, H, D)  predictor guesses of the next notes
    tgt_emb: torch.Tensor   # (B, H, D)  the notes it should have guessed
    extra: dict = field(default_factory=dict)


class LossTerm(nn.Module):
    name: str = "term"

    def forward(self, model: nn.Module, fwd: Forward) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def after_step(self, step: int) -> None:
        pass
