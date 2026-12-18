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


# --- S3: progress block -----------------------------------------------------------------------

from jepa_research.regularizers.streams import ProgTerm  # noqa: E402

PROG = ("streams.prog.enabled=true",)


def _prog_fwd(B=6, T=4, D=16, later_dt=None):
    emb = torch.randn(B, T, D, requires_grad=True)
    later = torch.randn(B, 1, D, requires_grad=True)
    dt = torch.full((B,), 6.0) if later_dt is None else later_dt
    f = Forward(emb, None, None, None, None, None, None)
    f.extra.update(later_emb=later, later_dt=dt)
    return f, emb, later


def test_prog_touches_only_its_block_and_both_kinds_of_frame():
    f, emb, later = _prog_fwd()
    out = ProgTerm(4, 8, weight=1.0, margin=0.5, eps=1e-4)(None, f)
    out["loss"].backward()
    for g in (emb.grad.abs().sum(dim=(0, 1)), later.grad.abs().sum(dim=(0, 1))):
        assert (g[4:8] > 0).all() and g[:4].sum() == 0 and g[8:].sum() == 0
    assert {"rank_loss", "wrong_order", "rest_wrong_order", "far_dist", "later_dt"} <= set(out)


def test_prog_is_scale_invariant_and_drops_ties_at_the_episode_end():
    torch.manual_seed(0)
    f, _, _ = _prog_fwd()
    term = ProgTerm(4, 8, weight=1.0, margin=0.1, eps=0.0)
    base = term(None, f)["rank_loss"]
    g = Forward(f.emb * 100, None, None, None, None, None, None, extra={**f.extra, "later_emb": f.extra["later_emb"] * 100})
    torch.testing.assert_close(term(None, g)["rank_loss"], base)
    # 5 frames -> 10 triples; a later frame tied with frame 3 (clip at the episode end) drops the 3
    # triples that hold both, since their order is unknown
    assert float(term(None, f)["triples"]) == 10
    f2, _, _ = _prog_fwd(later_dt=torch.tensor([3.0, 3.0, 3.0, 5.0, 5.0, 5.0]))
    assert float(term(None, f2)["triples"]) == 8.5


def test_block_distances_become_monotone_in_time_on_a_trajectory():
    """Synthetic: a progress factor that grows along each episode, mixed with a large per-episode
    constant and large frame noise. A linear block trained on the ranking loss alone ends up
    reading progress, and its distances order the frames by time."""
    g = torch.Generator().manual_seed(0)
    B, T = 256, 4
    dt = torch.randint(1, 11, (B,), generator=g).float() + 3                      # later frame at 4..13
    times = torch.cat([torch.arange(T).float().expand(B, T), dt[:, None]], 1)     # (B, 5)
    speed = 0.5 + torch.rand(B, 1, generator=g)
    prog = torch.randn(B, 1, generator=g) + speed * times                          # monotone per episode
    const = 3.0 * torch.randn(B, 1, generator=g).expand(B, T + 1)                  # per episode, no order
    noise = torch.randn(B, T + 1, 3, generator=g)
    x = torch.cat([prog[..., None], const[..., None], noise], -1)                  # (B, 5, 5)
    x = x @ torch.linalg.qr(torch.randn(5, 5, generator=g))[0]
    w = torch.randn(5, 2, generator=g, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    term = ProgTerm(0, 2, weight=1.0, margin=0.1, eps=1e-4)

    def fwd():
        z = x @ w
        f = Forward(z[:, :T], None, None, None, None, None, None)
        f.extra.update(later_emb=z[:, T:], later_dt=dt)
        return f, z

    first = float(term(None, fwd()[0])["wrong_order"])
    for _ in range(400):
        loss = term(None, fwd()[0])["loss"]
        opt.zero_grad(); loss.backward(); opt.step()
    f, z = fwd()
    out = term(None, f)
    assert first > 0.2 and float(out["wrong_order"]) < 0.02, (first, float(out["wrong_order"]))
    zz = (z - z.mean((0, 1))).detach().flatten(0, 1)
    top = torch.linalg.svd(zz, full_matrices=False).Vh[0]
    r = torch.corrcoef(torch.stack([zz @ top, prog.flatten()]))[0, 1].abs()
    assert r > 0.95, float(r)


def test_later_frame_is_from_the_same_episode_fixed_per_clip_and_clipped(tmp_path):
    from test_frame_reader import cfg_for as fr_cfg, make_h5
    import h5py

    path = make_h5(tmp_path / "d.h5", ep_lens=(37, 50, 23, 64))
    cfg = fr_cfg(path, "frames")
    cfg.streams.prog.enabled = True
    from jepa_research.data import load_dataset

    ds = load_dataset(cfg)
    raw = h5py.File(path)["pixels"]
    fs, n = ds.frameskip, ds.num_steps
    ends_seen = 0
    for i in range(len(ds)):
        ep, start = ds.clip_indices[i]
        item = ds[i]
        u = ds.later_step(i)
        assert u == ds.later_step(i)                                   # same frame every time it's read
        row = ds.frame_rows(i)[-1] + u * fs
        assert 0 <= u <= cfg.streams.prog.max_ahead
        assert row < int(ds.base.offsets[ep]) + int(ds.base.lengths[ep])  # never past the episode end
        assert torch.equal(item["pixels_later"][0], torch.from_numpy(raw[row]).permute(2, 0, 1))
        assert float(item["later_dt"]) == n - 1 + u
        ends_seen += u == 0
    assert ends_seen > 0                                               # clips at an episode end exist
    us = [ds.later_step(i) for i in range(0, len(ds), 3)]
    assert len(set(us)) > 5                                            # and the draw does vary


def test_later_frame_goes_through_the_encoder_with_the_clip(smoke_cfg, fake):
    """BatchNorm in the projector: the later note must equal encoding all 5 frames in one pass."""
    from jepa_research.train import jepa_forward

    cfg = smoke_cfg(*PROG)
    tr = Trainer(cfg, data=fake(later=True), run_dir=None)
    batch = next(iter(tr.data.train))
    fwd, _ = jepa_forward(tr.model, dict(batch), cfg)
    torch.manual_seed(0)
    joint = tr.model.encode({"pixels": torch.cat([batch["pixels"], batch["pixels_later"]], 1),
                             "action": torch.nan_to_num(batch["action"])})["emb"]
    torch.testing.assert_close(fwd.extra["later_emb"], joint[:, 4:])
    torch.testing.assert_close(fwd.emb, joint[:, :4])
    assert fwd.tgt_emb.shape[1] == cfg.num_preds * 0 + 3  # targets still from the 4 clip frames only


def test_prog_names_overlap_and_off_by_default(smoke_cfg, fake, tmp_path):
    D = smoke_cfg().embed_dim
    assert smoke_cfg(*PROG).run_name == "smoke-sigreg-none-prog-s0"
    assert smoke_cfg("aux_loss=idm", *SLOW, *PROG).run_name == "smoke-sigreg-idm-slow-prog-s0"
    assert list(smoke_cfg(*PROG).streams.prog.range) == [D - 48, D - 24]
    with pytest.raises(ValueError, match="overlaps"):
        smoke_cfg(*SLOW, *PROG, "streams.prog.range=[-30,-10]")
    smoke_cfg(SLOW[0], "streams.prog.range=[-30,-10]")  # overlap allowed while prog is off
    # off: data without later frames works, and prog settings are never read
    a = smoke_cfg("trainer.max_steps=3")
    b = smoke_cfg("trainer.max_steps=3", "streams.prog.weight=99", "streams.prog.max_ahead=2")
    Trainer(a, data=fake(), run_dir=tmp_path / "a").fit()
    Trainer(b, data=fake(), run_dir=tmp_path / "b").fit()
    la, lb = (pd.read_csv(tmp_path / r / "train.csv") for r in "ab")
    pd.testing.assert_series_equal(la["loss"], lb["loss"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="later frame"):
        Trainer(smoke_cfg(*PROG, "trainer.max_steps=2"), data=fake(), run_dir=tmp_path / "c").fit()


@pytest.mark.parametrize("aux", ["none", "idm"])
def test_prog_runs_with_both_aux_settings_and_logs(aux, smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg(f"aux_loss={aux}", *SLOW, *PROG, "trainer.max_steps=5", "trainer.log_every=2")
    Trainer(cfg, data=fake(later=True), run_dir=tmp_path).fit()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    for r in rows:
        assert 0 <= float(r["prog/wrong_order"]) <= 1 and 0 <= float(r["prog/rest_wrong_order"]) <= 1
        assert 3 <= float(r["prog/later_dt"]) <= 13 and float(r["prog/rank_loss"]) >= 0
        assert 1 <= float(r["prog/eff_rank"]) <= 24 and "slow/slowness" in r
    saved = OmegaConf.load(tmp_path / "config.yaml")
    D = cfg.embed_dim
    assert list(saved.streams.prog.range) == [D - 48, D - 24] and saved.streams.prog.enabled is True
    assert "prog/wrong_order" in list(csv.DictReader(open(tmp_path / "val.csv")))[0]
