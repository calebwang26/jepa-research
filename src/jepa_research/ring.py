"""I15 compass ring, model side: LeWM's JEPA with a path-integrating ring block in the note.

Design and why: docs/ideas/I15-compass-ring.md. Math and loss: regularizers/ring.py.

RingJEPA is LeWM's JEPA (third_party/le-wm/jepa.py, unchanged) with two methods
overridden, so every user of the model (training, the eval's open-loop dreams,
sleep, and the CEM planner through JEPA.rollout / get_cost) gets the ring:

  encode   after the projector, each pair of the ring block [lo, hi) is put on
           the unit circle. The planner and the probes see these numbers.
  predict  LeWM's predictor still guesses every dim, but its guess for the ring
           dims is thrown away. The next ring is the current ring (the note the
           guess is made from, i.e. position t for the guess of t + 1) turned by
           one angle per pair:
               theta = theta_max * tanh(MLP([action embedding_t, W z_t]))
           W z_t is a small linear view of the whole current note (note_view
           numbers, default 16; 0 = the action alone). The angle has to depend
           on the scene: the cube only turns when the gripper touches it.

The MLP's last layer starts at zero, so at step 0 theta = 0 everywhere: the ring
starts as "keep the angle you had" and learns to turn.

Saving and loading: the trainer writes config.json with
`_target_: jepa_research.ring.RingJEPA` and the ring_* arguments below
(lewm.model_config), so stable_worldmodel's load_pretrained (hydra instantiate)
and our evaluation.load_model rebuild this class. Needs jepa_research importable
(it is, after `uv sync`).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .lewm import ensure_importable
from .regularizers.ring import ring_normalize, rotate

ensure_importable()
from jepa import JEPA  # noqa: E402  (third_party/le-wm/jepa.py)


class ThetaNet(nn.Module):
    """One turning angle per ring pair from the step's action embedding and a small view of the note."""

    def __init__(self, note_dim: int, act_dim: int, n_pairs: int, note_view: int, hidden: int, theta_max: float):
        super().__init__()
        self.view = nn.Linear(note_dim, note_view) if note_view > 0 else None
        self.mlp = nn.Sequential(nn.Linear(act_dim + max(note_view, 0), hidden), nn.GELU(), nn.Linear(hidden, n_pairs))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.theta_max = theta_max

    def forward(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        x = act_emb if self.view is None else torch.cat([act_emb, self.view(emb)], dim=-1)
        return self.theta_max * torch.tanh(self.mlp(x).float())


class RingJEPA(JEPA):
    def __init__(self, encoder, predictor, action_encoder, projector=None, pred_proj=None, *,
                 ring_lo: int, ring_hi: int, ring_note_dim: int, ring_act_dim: int,
                 ring_note_view: int = 16, ring_hidden: int = 64, ring_theta_max: float = math.pi,
                 ring_eps: float = 1e-6):
        super().__init__(encoder, predictor, action_encoder, projector, pred_proj)
        if (ring_hi - ring_lo) % 2 or not 0 <= ring_lo < ring_hi <= ring_note_dim:
            raise ValueError(f"ring block [{ring_lo}, {ring_hi}) must be an even-sized range inside the note")
        self.ring_lo, self.ring_hi, self.ring_eps = int(ring_lo), int(ring_hi), float(ring_eps)
        self.theta_net = ThetaNet(ring_note_dim, ring_act_dim, (ring_hi - ring_lo) // 2,
                                  ring_note_view, ring_hidden, ring_theta_max)

    def normalize_ring(self, z: torch.Tensor) -> torch.Tensor:
        return ring_normalize(z, self.ring_lo, self.ring_hi, self.ring_eps)

    def encode(self, info):
        info = super().encode(info)
        info["emb"] = self.normalize_ring(info["emb"])
        return info

    def ring_theta(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """(B, T, D), (B, T, A) -> (B, T, K) angles, in radians."""
        return self.theta_net(emb, act_emb)

    def predict(self, emb, act_emb):
        preds = super().predict(emb, act_emb)
        lo, hi = self.ring_lo, self.ring_hi
        turned = rotate(emb[..., lo:hi], self.ring_theta(emb, act_emb))
        ring = ring_normalize(turned, 0, hi - lo, self.ring_eps).to(preds.dtype)  # stays on the circle in long dreams
        return torch.cat([preds[..., :lo], ring, preds[..., hi:]], dim=-1)
