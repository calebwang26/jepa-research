"""Each loss term on fake inputs where we know the right answer."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from jepa_research.data import episode_split
from jepa_research.regularizers.anti_collapse import EMATarget, VICRegTerm, vicreg_terms
from jepa_research.regularizers.aux import IDMTerm
from jepa_research.regularizers.base import Forward


# --- VICReg ---------------------------------------------------------------------------


def test_vicreg_punishes_collapse_not_healthy_notes():
    collapsed = torch.ones(512, 16)                  # every frame -> the same note
    healthy = torch.randn(512, 16)                   # spread 1, independent slots
    var_c, cov_c = vicreg_terms(collapsed)
    var_h, cov_h = vicreg_terms(healthy)
    assert var_c > 0.95                              # std 0 instead of 1
    assert var_h < 0.05
    assert cov_h < 0.05


def test_vicreg_punishes_copied_slots():
    z = torch.randn(512, 8)
    z[:, 1] = z[:, 0]                                # slot 1 is a copy of slot 0
    _, cov_copy = vicreg_terms(z)
    _, cov_ok = vicreg_terms(torch.randn(512, 8))
    assert cov_copy > 10 * cov_ok


def test_vicreg_term_averages_over_clip_positions():
    emb = torch.randn(64, 4, 8)
    fwd = Forward(emb, emb, emb, emb, emb, emb, emb)
    out = VICRegTerm(var_weight=1.0, cov_weight=0.04, std_target=1.0)(None, fwd)
    var_l, cov_l = zip(*(vicreg_terms(emb[:, t]) for t in range(4)))
    expected = torch.stack(var_l).mean() + 0.04 * torch.stack(cov_l).mean()
    torch.testing.assert_close(out["loss"], expected)


# --- EMA target -------------------------------------------------------------------------


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 3)
        self.projector = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))


def test_ema_update_formula_and_no_gradients():
    model = _Tiny()
    ema = EMATarget(model, momentum_start=0.9, momentum_end=1.0, total_steps=10)
    assert not any(p.requires_grad for p in ema.parameters())

    before = ema.encoder.weight.clone()
    with torch.no_grad():
        model.encoder.weight.add_(1.0)               # the online model moves
    m = ema.update(model, step=0)
    assert m == pytest.approx(0.9)
    torch.testing.assert_close(ema.encoder.weight, m * before + (1 - m) * model.encoder.weight)


def test_ema_momentum_schedule_endpoints():
    ema = EMATarget(_Tiny(), momentum_start=0.996, momentum_end=1.0, total_steps=100)
    assert ema.momentum(0) == pytest.approx(0.996)
    assert ema.momentum(50) == pytest.approx(0.998)
    assert ema.momentum(100) == pytest.approx(1.0)
    assert ema.momentum(500) == pytest.approx(1.0)


# --- IDM ------------------------------------------------------------------------------


def _fwd(B=6, T=4, H=3, D=8, A=10):
    emb = torch.randn(B, T, D, requires_grad=True)
    pred = torch.randn(B, H, D, requires_grad=True)
    act = torch.randn(B, T, A)
    return Forward(emb, emb, act, emb[:, :H], emb[:, :H], pred, emb[:, 1:]), emb, pred


def test_idm_shapes_and_both_terms():
    fwd, _, _ = _fwd()
    out = IDMTerm(embed_dim=8, action_dim=10, hidden=256, alpha_inv=1.0, alpha_pid=1.0)(None, fwd)
    assert out["loss"].ndim == 0
    torch.testing.assert_close(out["loss"].detach(), out["enc_loss"] + out["pred_loss"])


def test_idm_predictor_term_blocks_gradient_into_z_t():
    """Paper Eq. 3: h(sg(z_t), zhat_{t+1}). Only the predictor's guess gets gradient."""
    fwd, emb, pred = _fwd()
    term = IDMTerm(embed_dim=8, action_dim=10, hidden=256, alpha_inv=0.0, alpha_pid=1.0)
    term(None, fwd)["loss"].backward()
    assert emb.grad is None or emb.grad.abs().sum() == 0
    assert pred.grad[:, -1].abs().sum() > 0          # last context position only
    assert pred.grad[:, :-1].abs().sum() == 0


def test_idm_encoder_term_uses_all_consecutive_pairs():
    fwd, emb, _ = _fwd(T=4)
    term = IDMTerm(embed_dim=8, action_dim=10, hidden=256, alpha_inv=1.0, alpha_pid=0.0)
    term(None, fwd)["loss"].backward()
    assert all(emb.grad[:, t].abs().sum() > 0 for t in range(4))  # pairs (0,1), (1,2), (2,3)


# --- episode split -------------------------------------------------------------------------


def test_episode_split_never_shares_an_episode_and_is_fixed_by_data_seed():
    clip_episode = np.repeat(np.arange(50), 20)      # 50 episodes, 20 clips each
    tr, va, n_tr, n_va = episode_split(clip_episode, 0.9, data_seed=0)
    assert (n_tr, n_va) == (45, 5)
    assert set(clip_episode[tr]).isdisjoint(clip_episode[va])
    assert len(tr) + len(va) == len(clip_episode)
    tr2, va2, _, _ = episode_split(clip_episode, 0.9, data_seed=0)
    assert np.array_equal(va, va2)                   # same data_seed -> same split
    _, va3, _, _ = episode_split(clip_episode, 0.9, data_seed=1)
    assert not np.array_equal(va, va3)
