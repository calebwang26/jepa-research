"""I13 streams: fixed blocks of the note with their own loss (S2: slow)."""

from __future__ import annotations

import csv

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research.regularizers.base import Forward
from jepa_research.regularizers.streams import SlowTerm, resolve_range, slowness
from jepa_research.train import Trainer

SLOW = ("streams.slow.enabled=true",)


def _fwd(B=6, T=4, D=16):
    emb = torch.randn(B, T, D, requires_grad=True)
    act_emb = torch.randn(B, T, D, requires_grad=True)
    pred = torch.randn(B, 3, D, requires_grad=True)
    return Forward(emb, act_emb, torch.randn(B, T, 10), emb[:, :3], act_emb[:, :3], pred, emb[:, 1:]), emb, act_emb, pred


# --- block bounds ---------------------------------------------------------------------------


def test_ranges_resolve_to_explicit_indices_and_bad_ones_are_refused():
    assert resolve_range([-24, 0], 192) == [168, 192]   # last 24 = 1/8, the default
    assert resolve_range([0, 24], 192) == [0, 24]
    assert resolve_range([-48, -24], 192) == [144, 168]
    for bad in ([180, 200], [24, 24], [30, 10], [-200, 0]):
        with pytest.raises(ValueError, match="outside"):
            resolve_range(bad, 192)


def test_saved_config_names_the_exact_block_dims(smoke_cfg, fake, tmp_path):
    """The eval reads the block from config.yaml: explicit [lo, hi] and enabled, never a bare size."""
    cfg = smoke_cfg(*SLOW, "trainer.max_steps=2")
    D = cfg.embed_dim
    assert list(cfg.streams.slow.range) == [D - 24, D]
    Trainer(cfg, data=fake(), run_dir=tmp_path).fit()
    saved = OmegaConf.load(tmp_path / "config.yaml")
    assert list(saved.streams.slow.range) == [D - 24, D] and saved.streams.slow.enabled is True
    off = smoke_cfg()  # off by default, range still explicit so the eval can skip it by `enabled`
    assert off.streams.slow.enabled is False and list(off.streams.slow.range) == [D - 24, D]
    with pytest.raises(ValueError, match="outside"):
        smoke_cfg(*SLOW, f"streams.slow.range=[{D - 4},{D + 4}]")


def test_loss_touches_only_the_block():
    fwd, emb, act_emb, pred = _fwd(D=16)
    out = SlowTerm(10, 14, weight=1.0, eps=1e-4)(None, fwd)
    out["loss"].backward()
    g = emb.grad.abs().sum(dim=(0, 1))
    assert (g[10:14] > 0).all()
    assert g[:10].sum() == 0 and g[14:].sum() == 0              # rest of the note: nothing
    assert act_emb.grad is None and pred.grad is None           # action encoder, predictor: nothing
    assert {"slowness", "var", "rest_slowness", "rest_var"} <= set(out)


# --- the loss itself --------------------------------------------------------------------------


def test_slowness_is_scale_invariant_and_reads_0_to_2():
    """Variance in the graph: rescaling a dim changes nothing, so the block can't win by shrinking."""
    torch.manual_seed(0)
    b = torch.randn(64, 4, 5)
    s, _ = slowness(b, eps=0.0)
    for c in (0.01, 1.0, 100.0):
        torch.testing.assert_close(slowness(c * b, eps=0.0)[0], s)
    assert 1.6 < float(s) < 2.4                                   # independent frames: about 2
    const = torch.randn(64, 1, 5).expand(64, 4, 5)                # constant within each clip: 0
    assert float(slowness(const, eps=0.0)[0]) == 0.0
    # and shrinking does not lower the loss: zero gradient along the block's own scale
    x = b.clone().requires_grad_(True)
    slowness(x, eps=0.0)[0].backward()
    assert abs(float((x.grad * b).sum())) < 1e-5


def test_block_learns_to_read_the_slow_factor_not_the_fast_one():
    """Synthetic SFA check: inputs mix one slow factor (fixed per clip, small drift), one fast
    factor (fresh every frame, larger) and noise. A linear block trained on slowness alone
    ends up reading the slow one."""
    g = torch.Generator().manual_seed(0)
    B, T = 256, 4
    slow_f = torch.randn(B, 1, generator=g) + 0.05 * torch.randn(B, T, generator=g).cumsum(1)
    fast_f = 2.0 * torch.randn(B, T, generator=g)
    noise = torch.randn(B, T, 4, generator=g)
    x = torch.cat([slow_f[..., None], fast_f[..., None], noise], -1)       # (B, T, 6)
    mix = torch.linalg.qr(torch.randn(6, 6, generator=g))[0]              # factors are not axis-aligned
    x = x @ mix
    w = torch.randn(6, 2, generator=g, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    term = SlowTerm(0, 2, weight=1.0, eps=1e-4)
    for _ in range(400):
        z = x @ w
        loss = term(None, Forward(z, None, None, None, None, None, None))["loss"]
        opt.zero_grad(); loss.backward(); opt.step()
    z = (x @ w).detach().flatten(0, 1)
    for d in range(2):
        r_slow = torch.corrcoef(torch.stack([z[:, d], slow_f.flatten()]))[0, 1].abs()
        r_fast = torch.corrcoef(torch.stack([z[:, d], fast_f.flatten()]))[0, 1].abs()
        assert r_slow > 0.95 and r_fast < 0.1, (d, float(r_slow), float(r_fast))


# --- in training ------------------------------------------------------------------------------


def test_off_by_default_and_existing_arms_bit_identical(smoke_cfg, fake, tmp_path):
    """Disabled, no setting of the block is read: same losses to the last bit, same run name."""
    a = smoke_cfg("aux_loss=idm", "trainer.max_steps=4")
    b = smoke_cfg("aux_loss=idm", "trainer.max_steps=4", "streams.slow.weight=99", "streams.slow.range=[0,8]")
    assert a.run_name == b.run_name == "smoke-sigreg-idm-s0"
    Trainer(a, data=fake(), run_dir=tmp_path / "a").fit()
    tr = Trainer(b, data=fake(), run_dir=tmp_path / "b")
    assert not any(t.name == "slow" for t in tr.terms)
    tr.fit()
    la, lb = (pd.read_csv(tmp_path / r / "train.csv") for r in "ab")
    assert list(la.columns) == list(lb.columns) and not any(c.startswith("slow/") for c in la.columns)
    pd.testing.assert_series_equal(la["loss"], lb["loss"], rtol=0, atol=0)


@pytest.mark.parametrize("aux", ["none", "idm"])
def test_runs_with_both_aux_settings_and_logs_the_block(aux, smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg(f"aux_loss={aux}", *SLOW, "trainer.max_steps=5", "trainer.log_every=2")
    assert cfg.run_name == f"smoke-sigreg-{aux}-slow-s0"
    Trainer(cfg, data=fake(), run_dir=tmp_path).fit()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert [int(r["step"]) for r in rows] == [2, 4, 5]
    D = cfg.embed_dim
    for r in rows:
        assert 0 <= float(r["slow/slowness"]) and float(r["slow/var"]) > 0 and float(r["slow/rest_var"]) > 0
        assert 1 <= float(r["slow/eff_rank"]) <= 24 and 1 <= float(r["slow/rest_eff_rank"]) <= D - 24
    val = list(csv.DictReader(open(tmp_path / "val.csv")))
    assert "slow/slowness" in val[0]
