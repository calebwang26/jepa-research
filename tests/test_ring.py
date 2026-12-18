"""I15 compass ring: unit-circle pairs in the note, turned by a learned angle per step."""

from __future__ import annotations

import csv
import json
import math

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research.evaluation import load_model, stream_blocks
from jepa_research.lewm import build_model, model_config
from jepa_research.regularizers.base import Forward
from jepa_research.regularizers.ring import RingTerm, circular_moments, pair_copying, ring_normalize, rotate
from jepa_research.train import Trainer, compute_losses

RING = ("streams.ring.enabled=true",)


def _model(smoke_cfg, *over, seed=0):
    cfg = smoke_cfg(*RING, *over)
    torch.manual_seed(seed)
    return build_model(model_config(cfg, 2)), cfg


def _batch(B=4, T=4, img=56, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"pixels": torch.randn(B, T, 3, img, img, generator=g), "action": torch.randn(B, T, 10, generator=g)}


def _turn_on_theta(model, scale=0.5):
    """The theta MLP's last layer starts at zero (theta = 0); give it weights so theta varies."""
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        last = model.theta_net.mlp[-1]
        last.weight.copy_(scale * torch.randn(last.weight.shape, generator=g))
        last.bias.copy_(scale * torch.randn(last.bias.shape, generator=g))


# --- math ---------------------------------------------------------------------------------------


def test_rotate_and_normalize():
    z = torch.randn(5, 3, 12)
    n = ring_normalize(z, 4, 10, 1e-8)
    torch.testing.assert_close(n[..., :4], z[..., :4])
    torch.testing.assert_close(n[..., 10:], z[..., 10:])
    torch.testing.assert_close(n[..., 4:10].unflatten(-1, (3, 2)).norm(dim=-1), torch.ones(5, 3, 3))
    ring = n[..., 4:10]
    torch.testing.assert_close(rotate(ring, torch.zeros(5, 3, 3)), ring)                  # theta 0: unchanged
    back = rotate(rotate(ring, torch.full((5, 3, 3), 0.7)), torch.full((5, 3, 3), -0.7))
    torch.testing.assert_close(back, ring)
    q = rotate(torch.tensor([1.0, 0.0]), torch.tensor([math.pi / 2]))                      # (1,0) -> (0,1)
    torch.testing.assert_close(q, torch.tensor([0.0, 1.0]), atol=1e-6, rtol=0)


def test_uniformity_reads_collapse_and_spread():
    phi = torch.rand(512, 4, 3) * 2 * math.pi
    spread = torch.stack([phi.cos(), phi.sin()], -1)
    m1, m2 = circular_moments(spread)
    assert m1.max() < 0.03 and m2.max() < 0.03
    same = torch.stack([torch.ones(512, 4, 3), torch.zeros(512, 4, 3)], -1)
    m1, m2 = circular_moments(same)
    torch.testing.assert_close(m1, torch.ones(4, 3))
    torch.testing.assert_close(m2, torch.ones(4, 3))
    two_clumps = same * torch.where(torch.arange(512) % 2 == 0, 1.0, -1.0).view(-1, 1, 1, 1)
    m1, m2 = circular_moments(two_clumps)                                                    # m1 fooled, m2 not
    assert m1.max() < 1e-6 and float(m2.min()) > 0.99
    copies = torch.stack([phi[:, 0, :1].expand(-1, 3) + torch.tensor([0.0, 1.0, 2.0])], 0)[0]
    u = torch.stack([copies.cos(), copies.sin()], -1)                                       # (512, 3, 2) offsets
    assert float(pair_copying(u)) > 0.99
    assert float(pair_copying(spread[:, 0])) < 0.15


# --- the model ----------------------------------------------------------------------------------


def test_off_by_default_model_config_and_losses_bit_identical(smoke_cfg, fake, tmp_path):
    a = smoke_cfg("aux_loss=idm", "trainer.max_steps=4")
    b = smoke_cfg("aux_loss=idm", "trainer.max_steps=4", "streams.ring.uniform_weight=99",
                  "streams.ring.range=[0,6]", "streams.ring.hidden=7")
    assert a.run_name == b.run_name == "smoke-sigreg-idm-s0"
    assert model_config(a, 2) == model_config(b, 2) and "ring_lo" not in model_config(a, 2)
    assert model_config(a, 2)._target_ == "jepa.JEPA"
    Trainer(a, data=fake(), run_dir=tmp_path / "a").fit()
    tr = Trainer(b, data=fake(), run_dir=tmp_path / "b")
    assert type(tr.model).__name__ == "JEPA" and tr.terms[0].skip is None
    assert not any(t.name == "ring" for t in tr.terms)
    tr.fit()
    la, lb = (pd.read_csv(tmp_path / r / "train.csv") for r in "ab")
    assert list(la.columns) == list(lb.columns) and not any(c.startswith("ring/") for c in la.columns)
    pd.testing.assert_series_equal(la["loss"], lb["loss"], rtol=0, atol=0)


def test_names_ranges_and_refusals(smoke_cfg):
    D = smoke_cfg().embed_dim
    assert smoke_cfg(*RING).run_name == "smoke-sigreg-none-ring-s0"
    assert smoke_cfg("aux_loss=idm", *RING).run_name == "smoke-sigreg-idm-ring-s0"
    assert list(smoke_cfg(*RING).streams.ring.range) == [D - 64, D - 48]
    # the default fits next to both other blocks' defaults
    smoke_cfg(*RING, "streams.slow.enabled=true", "streams.prog.enabled=true")
    with pytest.raises(ValueError, match="overlaps"):
        smoke_cfg(*RING, "streams.slow.enabled=true", "streams.ring.range=[-16,0]")
    with pytest.raises(ValueError, match="even"):
        smoke_cfg(*RING, "streams.ring.range=[0,7]")
    for other in ("sur.enabled=true", "evo.enabled=true"):
        with pytest.raises(ValueError, match="not supported"):
            smoke_cfg(*RING, other)


def test_encoded_ring_pairs_are_unit_norm(smoke_cfg):
    model, cfg = _model(smoke_cfg)
    lo, hi = model.ring_lo, model.ring_hi
    assert (lo, hi) == (cfg.embed_dim - 64, cfg.embed_dim - 48)
    emb = model.encode(_batch())["emb"]
    torch.testing.assert_close(emb[..., lo:hi].unflatten(-1, (-1, 2)).norm(dim=-1), torch.ones(4, 4, 8))
    assert (emb[..., :lo].abs() > 1.5).any()  # the rest is not squashed


def test_theta_zero_keeps_the_ring_and_theta_turns_it(smoke_cfg):
    model, _ = _model(smoke_cfg)
    model.eval()
    lo, hi = model.ring_lo, model.ring_hi
    out = model.encode(_batch())
    emb, act = out["emb"][:, :3], out["act_emb"][:, :3]
    pred = model.predict(emb, act)
    torch.testing.assert_close(pred[..., lo:hi], emb[..., lo:hi])                        # fresh: theta == 0
    _turn_on_theta(model)
    pred = model.predict(emb, act)
    theta = model.ring_theta(emb, act)
    assert theta.shape == (4, 3, 8) and theta.abs().max() <= math.pi and theta.abs().mean() > 0.05
    torch.testing.assert_close(pred[..., lo:hi], rotate(emb[..., lo:hi], theta))
    plain = super(type(model), model).predict(emb, act)                                   # LeWM's own guess
    torch.testing.assert_close(pred[..., :lo], plain[..., :lo])
    torch.testing.assert_close(pred[..., hi:], plain[..., hi:])


def test_ring_prediction_loss_trains_theta_mlp_and_encoder(smoke_cfg):
    model, _ = _model(smoke_cfg)
    _turn_on_theta(model)
    lo, hi = model.ring_lo, model.ring_hi
    out = model.encode(_batch())
    pred = model.predict(out["emb"][:, :3], out["act_emb"][:, :3])
    (pred[..., lo:hi] - out["emb"][:, 1:, lo:hi]).pow(2).mean().backward()
    tn = model.theta_net
    for p in (tn.mlp[0].weight, tn.mlp[-1].weight, tn.view.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert sum(p.grad.abs().sum() for p in model.encoder.parameters() if p.grad is not None) > 0
    assert sum(p.grad.abs().sum() for p in model.action_encoder.parameters() if p.grad is not None) > 0
    # the predictor's own ring guess is discarded: the ring loss sends it nothing
    last = [m for m in model.pred_proj.modules() if isinstance(m, torch.nn.Linear)][-1]
    assert last.weight.grad is None or last.weight.grad[lo:hi].abs().sum() == 0


def test_action_only_view(smoke_cfg):
    model, _ = _model(smoke_cfg, "streams.ring.note_view=0")
    assert model.theta_net.view is None
    out = model.encode(_batch())
    assert model.ring_theta(out["emb"], out["act_emb"]).shape == (4, 4, 8)


# --- the loss terms -----------------------------------------------------------------------------


def test_sigreg_skips_the_ring_and_ring_term_pushes_only_the_ring(smoke_cfg):
    model, cfg = _model(smoke_cfg)
    tr_terms = Trainer.__init__.__globals__["build_anti_collapse"](cfg, model, 10)[0]
    sig = tr_terms[0]
    assert sig.skip == (model.ring_lo, model.ring_hi)
    emb = torch.randn(8, 4, cfg.embed_dim, requires_grad=True)
    fwd = Forward(emb, None, None, None, None, emb[:, 1:], emb[:, 1:])
    sig(None, fwd)["loss"].backward()
    g = emb.grad.abs().sum(dim=(0, 1))
    lo, hi = sig.skip
    assert g[lo:hi].sum() == 0 and (g[:lo] > 0).all() and (g[hi:] > 0).all()

    emb = ring_normalize(torch.randn(8, 4, cfg.embed_dim), lo, hi, 1e-6).requires_grad_(True)
    fwd = Forward(emb, None, None, emb[:, :3], None, emb[:, 1:], emb[:, 1:])
    out = RingTerm(lo, hi, weight=1.0)(None, fwd)
    out["loss"].backward()
    g = emb.grad.abs().sum(dim=(0, 1))
    assert g[lo:hi].sum() > 0 and g[:lo].sum() == 0 and g[hi:].sum() == 0
    assert {"uniformity", "resultant", "resultant2", "pair_copy", "ring_mse", "rest_mse", "norm_err"} <= set(out)


def test_sparse_penalty_reaches_theta(smoke_cfg):
    model, cfg = _model(smoke_cfg, "streams.ring.sparse_weight=1.0")
    _turn_on_theta(model)
    out = model.encode(_batch())
    emb, act = out["emb"], out["act_emb"]
    fwd = Forward(emb, act, None, emb[:, :3], act[:, :3], emb[:, 1:], emb[:, 1:])
    res = RingTerm(model.ring_lo, model.ring_hi, 0.1, sparse_weight=1.0)(model, fwd)
    res["loss"].backward()
    assert model.theta_net.mlp[-1].weight.grad.abs().sum() > 0 and res["sparse"] > 0


# --- in training, eval and the planner ----------------------------------------------------------


@pytest.mark.parametrize("aux", ["none", "idm"])
def test_trains_with_both_aux_settings_and_logs(aux, smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg(f"aux_loss={aux}", *RING, "trainer.max_steps=5", "trainer.log_every=2")
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path)
    assert type(tr.model).__name__ == "RingJEPA"
    tr.fit()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert [int(r["step"]) for r in rows] == [2, 4, 5]
    for r in rows:
        assert 0 <= float(r["ring/resultant"]) <= 1 and float(r["ring/theta_abs"]) >= 0
        assert 0 <= float(r["ring/theta_zero_frac"]) <= 1 and float(r["ring/norm_err"]) < 1e-3
        assert 1 <= float(r["ring/eff_rank"]) <= 16
    # theta left zero: training moved it
    assert float(rows[-1]["ring/theta_abs"]) > 0
    assert "ring/uniformity" in list(csv.DictReader(open(tmp_path / "val.csv")))[0]
    # the eval reads the block from the saved config and fits per-block readers on it
    saved = OmegaConf.load(tmp_path / "config.yaml")
    D = cfg.embed_dim
    blocks = stream_blocks(OmegaConf.to_container(saved.streams, resolve=True), D)
    assert list(blocks) == ["ring"] and blocks["ring"].tolist() == list(range(D - 64, D - 48))


def test_rollout_and_ema_target_variants_run(smoke_cfg, fake, tmp_path):
    from conftest import fake_data

    from jepa_research.sleep import dream

    cfg = smoke_cfg(*RING, "rollout.k=3", "trainer.max_steps=2")
    tr = Trainer(cfg, data=fake_data(t=6), run_dir=tmp_path / "r")
    _turn_on_theta(tr.model)
    out = tr.model.encode(_batch(T=6))
    guess = dream(tr.model, out["emb"], out["act_emb"], 3, 3)  # the rollout loss's dream: ring dynamics
    lo, hi = tr.model.ring_lo, tr.model.ring_hi
    torch.testing.assert_close(guess[..., lo:hi].unflatten(-1, (-1, 2)).norm(dim=-1), torch.ones(4, 3, 8))
    theta = tr.model.ring_theta(out["emb"][:, :3], out["act_emb"][:, :3])[:, -1]
    torch.testing.assert_close(guess[:, 0, lo:hi], rotate(out["emb"][:, 2, lo:hi], theta))
    tr.fit()
    assert "rollout/loss" in pd.read_csv(tmp_path / "r" / "train.csv").columns
    cfg = smoke_cfg(*RING, "anti_collapse=ema_target", "trainer.max_steps=2")
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path / "e")
    z = tr.ema.encode(_batch()["pixels"])
    lo, hi = tr.model.ring_lo, tr.model.ring_hi
    torch.testing.assert_close(z[..., lo:hi].unflatten(-1, (-1, 2)).norm(dim=-1), torch.ones(4, 4, 8))
    tr.fit()


def test_saved_checkpoint_reloads_as_ring_model_everywhere(smoke_cfg, fake, tmp_path):
    """config.json names RingJEPA, so stable_worldmodel's load_pretrained (the planner) and our
    load_model both rebuild it, and the reloaded model reproduces the ring prediction and rollout."""
    from stable_worldmodel.wm.utils import load_pretrained

    cfg = smoke_cfg(*RING, "trainer.max_steps=4")
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path / "run")
    _turn_on_theta(tr.model)  # so the comparison would catch a theta net that failed to load
    tr.fit()
    ck = tmp_path / "run" / "checkpoints"
    mcfg = json.loads((ck / "config.json").read_text())
    assert mcfg["_target_"] == "jepa_research.ring.RingJEPA" and mcfg["ring_lo"] == cfg.embed_dim - 64
    pt = ck / "weights_epoch_1.pt"

    mine = tr.model.eval()
    swm = load_pretrained(str(pt.resolve()), cache_dir=str(tmp_path / "cache")).eval()
    ours, _ = load_model(pt)
    batch = _batch()
    with torch.no_grad():
        ref = mine.encode(dict(batch))
        ref_pred = mine.predict(ref["emb"][:, :3], ref["act_emb"][:, :3])
        for m in (swm, ours):
            assert type(m).__name__ == "RingJEPA"
            out = m.encode(dict(batch))
            torch.testing.assert_close(out["emb"], ref["emb"])
            torch.testing.assert_close(m.predict(out["emb"][:, :3], out["act_emb"][:, :3]), ref_pred)
        assert mine.ring_theta(ref["emb"], ref["act_emb"]).abs().mean() > 0

        # the planner's imagination (JEPA.rollout, used by get_cost / CEM) runs the ring dynamics:
        # every imagined ring pair is on the unit circle and equals the turned previous ring
        B, S, H, T = 2, 3, 3, 5
        info = {"pixels": batch["pixels"][:B, None, :H].expand(B, S, H, 3, 56, 56).clone()}
        acts = torch.randn(B, S, T, 10)
        roll = swm.rollout(info, acts, history_size=H)["predicted_emb"]                  # (B, S, T+1, D)
        lo, hi = swm.ring_lo, swm.ring_hi
        ring = roll[..., lo:hi].unflatten(-1, (-1, 2))
        torch.testing.assert_close(ring.norm(dim=-1), torch.ones(ring.shape[:-1]))
        flat = roll.flatten(0, 1)
        act_emb = swm.action_encoder(acts.flatten(0, 1))
        j = T  # last imagined note: from notes j-H..j-1 and actions j-H..j-1
        theta = swm.ring_theta(flat[:, j - H : j], act_emb[:, j - H : j])[:, -1]
        torch.testing.assert_close(flat[:, j, lo:hi], rotate(flat[:, j - 1, lo:hi], theta), atol=1e-5, rtol=1e-5)


def test_compute_losses_with_ring_has_finite_grad(smoke_cfg, fake):
    cfg = smoke_cfg(*RING, "aux_loss=idm")
    tr = Trainer(cfg, data=fake())
    batch = next(iter(tr.data.train))
    loss, logs = compute_losses(tr.model, list(tr.terms), batch, cfg, rank=True)
    loss.backward()
    assert torch.isfinite(loss) and "ring/eff_rank" in logs
    assert all(torch.isfinite(p.grad).all() for p in tr.model.parameters() if p.grad is not None)
