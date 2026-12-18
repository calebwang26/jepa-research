"""Each loss term on fake inputs where we know the right answer."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from jepa_research.data import episode_split
from jepa_research.regularizers.anti_collapse import EMATarget, VICRegTerm, vicreg_terms
from jepa_research.regularizers.aux import BCTerm, IDMTerm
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


def test_idm_shuffled_actions_are_another_clips_and_otherwise_identical():
    """Each clip's target is the previous clip's actions; with the targets swapped back by hand,
    the shuffled term equals the plain one exactly (same head, both terms, same weights)."""
    fwd, emb, pred = _fwd(B=6, T=4)
    plain = IDMTerm(embed_dim=8, action_dim=10, hidden=32, alpha_inv=1.0, alpha_pid=1.0)
    shuf = IDMTerm(embed_dim=8, action_dim=10, hidden=32, alpha_inv=1.0, alpha_pid=1.0, shuffle_actions=True)
    shuf.load_state_dict(plain.state_dict())
    moved = Forward(fwd.emb, fwd.act_emb, fwd.action.roll(1, dims=0), fwd.ctx_emb, fwd.ctx_act, fwd.pred_emb, fwd.tgt_emb)
    a, b = shuf(None, fwd), plain(None, moved)
    for k in ("loss", "enc_loss", "pred_loss"):
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    assert not torch.equal(a["loss"], plain(None, fwd)["loss"])
    perm = torch.arange(6).roll(1)
    assert (perm != torch.arange(6)).all()                    # a derangement: no clip keeps its own actions
    a["loss"].backward()
    assert emb.grad.abs().sum() > 0 and pred.grad[:, -1].abs().sum() > 0  # gradient into encoder and predictor as usual
    with pytest.raises(ValueError, match="2 clips"):
        f1, _, _ = _fwd(B=1)
        shuf(None, f1)


def test_idm_shuffle_run_name_default_and_no_evo(smoke_cfg, fake, tmp_path):
    from jepa_research.train import Trainer

    assert smoke_cfg().idm.shuffle_actions is False and smoke_cfg("aux_loss=idm").run_name == "smoke-sigreg-idm-s0"
    assert smoke_cfg("aux_loss=idm", "idm.shuffle_actions=true").run_name == "smoke-sigreg-idmshuf-s0"
    assert smoke_cfg("idm.shuffle_actions=true").run_name == "smoke-sigreg-none-s0"  # no idm head, nothing to shuffle
    with pytest.raises(ValueError, match="shuffle_actions"):
        Trainer(smoke_cfg("aux_loss=idm", "idm.shuffle_actions=true", "evo.enabled=true"), data=fake(), run_dir=tmp_path)


# --- BC (control for IDM: action from one note) -------------------------------------------


def test_bc_sees_only_z_t_and_uses_the_same_frames_as_idm():
    """g(z_t) -> a_t on z_0 .. z_{T-2}: a guess for step t must not depend on z_{t+1}."""
    fwd, emb, pred = _fwd(T=4)
    term = BCTerm(embed_dim=8, action_dim=10, hidden=256, alpha=1.0)
    out = term(None, fwd)
    assert out["loss"].ndim == 0 and set(out) == {"loss", "enc_loss"}
    out["loss"].backward()
    assert all(emb.grad[:, t].abs().sum() > 0 for t in range(3))  # z_0, z_1, z_2 each used
    assert emb.grad[:, 3].abs().sum() == 0                        # z_3 has no a_3 target (same as idm)
    assert pred.grad is None                                      # nothing through the predictor
    # one note in, one guess out: changing z_{t+1} leaves the guess for t unchanged
    z = torch.randn(2, 4, 8)
    z2 = z.clone(); z2[:, 2] += 5.0
    torch.testing.assert_close(term.head(z[:, 1]), term.head(z2[:, 1]))


def test_bc_loss_is_alpha_times_mse_on_the_action():
    fwd, _, _ = _fwd(T=4)
    term = BCTerm(embed_dim=8, action_dim=10, hidden=256, alpha=0.5)
    out = term(None, fwd)
    want = torch.nn.functional.mse_loss(term.head(fwd.emb[:, :3]), fwd.action[:, :3])
    torch.testing.assert_close(out["enc_loss"], want.detach())
    torch.testing.assert_close(out["loss"].detach(), 0.5 * want.detach())


def test_bc_switch_run_name_head_width_and_default(smoke_cfg, fake, tmp_path):
    from jepa_research.train import Trainer

    assert smoke_cfg().aux_loss == "none" and "bc" not in smoke_cfg().run_name
    cfg = smoke_cfg("aux_loss=bc")
    assert cfg.run_name == "smoke-sigreg-bc-s0"
    assert (cfg.bc.hidden, cfg.bc.alpha) == (cfg.idm.hidden, cfg.idm.alpha_inv)  # same width and weight as idm
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path / "bc")
    (bc,) = [t for t in tr.terms if t.name == "bc"]
    assert bc.head.net[0].in_features == cfg.embed_dim and bc.head.net[0].out_features == cfg.bc.hidden
    tr.fit()
    rows = list(__import__("csv").DictReader(open(tmp_path / "bc" / "train.csv")))
    assert "bc/enc_loss" in rows[0] and "idm/enc_loss" not in rows[0]
    with pytest.raises(ValueError, match="aux_loss=idm"):
        Trainer(smoke_cfg("aux_loss=bc", "evo.enabled=true"), data=fake(), run_dir=tmp_path / "evo")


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
