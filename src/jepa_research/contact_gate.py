"""I17 (B) contact gate: the world part of the note stays put unless the hand touches something.

Design and why: docs/ideas/I17-body-and-contact.md. Switch: predictor.contact_gate.enabled
(run name -cgate). Off by default; when off, nothing here is built and the model is LeWM's JEPA.

The note z (D numbers) is split by a fixed index range into the BODY block [lo, hi) (the
robot's own state, streams.body's block) and the WORLD part (every other dim). A small head
reads the current note and the action and says how likely the gripper is in contact during
this step: g = sigmoid(head([z_t, act_emb_t])). The prediction of the next note is then

    body dims:   zhat_{t+1} = pred                       (the plain predictor's guess)
    world dims:  zhat_{t+1} = z_t + g * (pred - z_t)      (g = 0: "nothing touched it, it stays")

so with g = 1 everywhere this is exactly the plain predictor. The head is supervised by the
recorded gripper contact (ContactTerm, BCE; regularizers/body.py).

Why a subclass of LeWM's JEPA, with its own `_target_` in config.json: the planner
(cube_planning.py -> stable_worldmodel's load_pretrained) rebuilds the model with
hydra.instantiate(config.json) and calls model.rollout -> model.predict. Overriding predict
here means training, the rollout loss, sleep's dreams and the CEM planner all go through the
SAME gate, and a saved checkpoint reloads with it, with no change to the planner. The eval
machine needs `jepa_research` importable (PYTHONPATH=src, as scripts/eval_run.py already uses).

Gradient: by default (detach_gate=true) g is DETACHED in the prediction: the gate head is
trained only by the contact BCE, and the prediction loss cannot open the gate to explain
changes it doesn't want to route into the body block. That is the point of the prior: the
encoder, not the gate, has to move whatever changes without contact (the arm) into the body
block. detach_gate=false lets the prediction loss train the gate too (a softer prior).

What the contact BCE trains (regularizers/body.py, ContactTerm): the head reads z_t and
act_emb_t, so by default the BCE also reaches the encoder, projector and action encoder: the
whole note is supervised by the gripper contact sensor, not only the gate.
predictor.contact_gate.detach_inputs=true limits it to the gate head. The gate head only ever
sees real notes in training; in the planner it reads imagined ones it was never trained on.

Initialisation: the head's last layer starts with zero weights and bias `init_bias` (4.0:
g = 0.982), so training starts as (almost) the plain predictor and the gate closes only as
the head learns where contact isn't. Gates that start shut can stay shut (prior work:
docs/ideas/I17-body-and-contact.md).
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from .lewm import ensure_importable
from .regularizers.streams import resolve_range

ensure_importable()
from jepa import JEPA  # noqa: E402  (third_party/le-wm/jepa.py, unchanged)

TARGET = "jepa_research.contact_gate.GatedJEPA"


def gate_cfg(cfg: DictConfig):
    pr = cfg.get("predictor") or {}
    g = pr.get("contact_gate") if pr else None
    return g if g is not None and g.get("enabled") else None


def run_suffix(cfg: DictConfig) -> str:
    return "-cgate" if gate_cfg(cfg) is not None else ""


def resolve_contact_gate(cfg: DictConfig) -> None:
    """Fix the gate's body range in place: its own `body_range`, else streams.body's (which must be on).
    Refuses a range that disagrees with an enabled streams.body or overlaps another enabled block,
    and the gate together with evo."""
    g = gate_cfg(cfg)
    if g is None:
        return
    D = cfg.embed_dim
    st = cfg.get("streams") or {}
    body = st.get("body") if st else None
    body_on = body is not None and body.get("enabled")
    if g.get("body_range") is None:
        if not body_on:
            raise ValueError("predictor.contact_gate needs a body block: streams.body.enabled=true, "
                             "or predictor.contact_gate.body_range=[lo,hi]")
        g.body_range = list(body.range)
    else:
        g.body_range = resolve_range(g.body_range, D)
        if body_on and list(body.range) != list(g.body_range):
            raise ValueError(f"predictor.contact_gate.body_range {list(g.body_range)} differs from "
                             f"streams.body.range {list(body.range)}")
    if (cfg.get("evo") or {}).get("enabled"):
        # evo reads the predictor's insides (zeroes rows of pred_proj's last layer as "guess the
        # average"); with the gate in front of that output the meaning changes, so refuse, not guess
        raise ValueError("predictor.contact_gate with evo.enabled is not supported (evo edits pred_proj rows "
                         "that the gate then mixes with z_t)")
    # rollout.k > 1, sleep's dreams, SUR's JVP, the eval's drift and the planner all call
    # model.predict, so the gate applies inside each of them: allowed.
    lo, hi = g.body_range
    for name in ("slow", "prog"):
        b = st.get(name) if st else None
        if b is not None and b.get("enabled") and b.range[0] < hi and lo < b.range[1]:
            raise ValueError(f"predictor.contact_gate.body_range {[lo, hi]} overlaps streams.{name} {list(b.range)}")


def gate_model_args(cfg: DictConfig) -> dict:
    """What model_config adds to config.json when the gate is on (empty dict when off)."""
    g = gate_cfg(cfg)
    if g is None:
        return {}
    return {"_target_": TARGET, "embed_dim": int(cfg.embed_dim), "body_range": [int(v) for v in g.body_range],
            "gate_hidden": int(g.hidden), "init_bias": float(g.init_bias), "detach_gate": bool(g.detach_gate)}


class GatedJEPA(JEPA):
    """LeWM's JEPA with the contact gate on the world part of every prediction."""

    def __init__(self, encoder, predictor, action_encoder, projector=None, pred_proj=None, *,
                 embed_dim: int, body_range, gate_hidden: int = 64, init_bias: float = 4.0,
                 detach_gate: bool = True):
        super().__init__(encoder, predictor, action_encoder, projector, pred_proj)
        lo, hi = (int(v) for v in body_range)
        if not 0 <= lo < hi <= embed_dim:
            raise ValueError(f"body_range {[lo, hi]} is outside a {embed_dim}-dim note")
        self.body_range, self.detach_gate = (lo, hi), bool(detach_gate)
        # act_emb has embed_dim numbers too (LeWM's Embedder: emb_dim = embed_dim)
        self.contact_head = nn.Sequential(nn.Linear(2 * embed_dim, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
        nn.init.zeros_(self.contact_head[-1].weight)
        nn.init.constant_(self.contact_head[-1].bias, float(init_bias))
        world = torch.ones(embed_dim, dtype=torch.bool)
        world[lo:hi] = False
        # not saved in the state_dict: config.json's body_range is the one source of truth
        self.register_buffer("world_mask", world, persistent=False)

    def contact_logit(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """(B, T, D), (B, T, D) -> (B, T) logit of contact during the step from frame t to t+1."""
        return self.contact_head(torch.cat([emb, act_emb], dim=-1)).squeeze(-1)

    def gate(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.contact_logit(emb, act_emb))
        return g.detach() if self.detach_gate else g

    def predict(self, emb, act_emb):
        pred = super().predict(emb, act_emb)
        g = self.gate(emb, act_emb).unsqueeze(-1).to(pred.dtype)  # (B, T, 1)
        z = emb.to(pred.dtype)
        world = z + g * (pred - z)
        return torch.where(self.world_mask, world, pred)


def plain_config(model_cfg) -> dict:
    """config.json of a gated model -> the plain JEPA's (for code that must build LeWM's class)."""
    c = OmegaConf.to_container(model_cfg, resolve=True) if not isinstance(model_cfg, dict) else dict(model_cfg)
    for k in ("embed_dim", "body_range", "gate_hidden", "init_bias", "detach_gate"):
        c.pop(k, None)
    c["_target_"] = "jepa.JEPA"
    return c
