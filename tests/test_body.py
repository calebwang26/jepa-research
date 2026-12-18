"""I17: body block (streams.body, -body) and contact gate (predictor.contact_gate, -cgate)."""

from __future__ import annotations

import csv
import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from jepa_research.body import FEATURES, BodyClips, body_features
from jepa_research.contact_gate import GatedJEPA, plain_config
from jepa_research.data import load_dataset
from jepa_research.evaluation import stream_blocks
from jepa_research.lewm import build_model, model_config
from jepa_research.regularizers.base import Forward
from jepa_research.regularizers.body import BodyTerm, ContactTerm
from jepa_research.train import Trainer, jepa_forward, load_config

from conftest import SMOKE
from test_frame_reader import make_h5

BODY = ("streams.body.enabled=true",)
GATE = ("streams.body.enabled=true", "predictor.contact_gate.enabled=true")


# --- off = identical ----------------------------------------------------------------------------


def test_off_by_default_and_bit_identical(smoke_cfg, fake, tmp_path):
    """Disabled, no I17 setting is read: same run name, same model class and config.json, same losses."""
    a = smoke_cfg("aux_loss=idm", "trainer.max_steps=4")
    b = smoke_cfg("aux_loss=idm", "trainer.max_steps=4", "streams.body.weight=99", "streams.body.range=[0,8]",
                  "predictor.contact_gate.bce_weight=99", "predictor.contact_gate.init_bias=-9")
    assert a.streams.body.enabled is False and a.predictor.contact_gate.enabled is False
    assert a.run_name == b.run_name == "smoke-sigreg-idm-s0"
    assert model_config(b, 2) == model_config(a, 2) and model_config(a, 2)._target_ == "jepa.JEPA"
    Trainer(a, data=fake(), run_dir=tmp_path / "a").fit()
    tr = Trainer(b, data=fake(body=True), run_dir=tmp_path / "b")  # body columns in the batch, switches off
    assert not any(t.name in ("body", "cgate") for t in tr.terms) and type(tr.model).__name__ == "JEPA"
    tr.fit()
    la, lb = (pd.read_csv(tmp_path / r / "train.csv") for r in "ab")
    assert list(la.columns) == list(lb.columns) and not any(c.startswith(("body/", "cgate/")) for c in la.columns)
    pd.testing.assert_series_equal(la["loss"], lb["loss"], rtol=0, atol=0)
    assert json.loads((tmp_path / "a/checkpoints/config.json").read_text()) == \
        json.loads((tmp_path / "b/checkpoints/config.json").read_text())


# --- config: ranges, overlap, run names -----------------------------------------------------------


def test_ranges_run_names_and_overlap(smoke_cfg):
    D = smoke_cfg().embed_dim
    assert list(smoke_cfg().streams.body.range) == [D - 72, D - 48]
    assert smoke_cfg(*BODY).run_name == "smoke-sigreg-none-body-s0"
    assert smoke_cfg(*GATE, "aux_loss=idm").run_name == "smoke-sigreg-idm-body-cgate-s0"
    c = smoke_cfg(*GATE)
    assert list(c.predictor.contact_gate.body_range) == list(c.streams.body.range)
    # the three default blocks sit side by side
    smoke_cfg(*BODY, "streams.slow.enabled=true", "streams.prog.enabled=true")
    with pytest.raises(ValueError, match="overlaps"):
        smoke_cfg(*BODY, "streams.slow.enabled=true", f"streams.body.range=[{D - 30},{D - 6}]")
    with pytest.raises(ValueError, match="needs a body block"):
        smoke_cfg("predictor.contact_gate.enabled=true")
    with pytest.raises(ValueError, match="differs"):
        smoke_cfg(*GATE, "predictor.contact_gate.body_range=[0,24]")
    with pytest.raises(ValueError, match="overlaps"):
        smoke_cfg("predictor.contact_gate.enabled=true", "predictor.contact_gate.body_range=[-24,0]",
                  "streams.slow.enabled=true")
    with pytest.raises(ValueError, match="evo"):
        smoke_cfg(*GATE, "evo.enabled=true", "aux_loss=idm")
    g = smoke_cfg("predictor.contact_gate.enabled=true", "predictor.contact_gate.body_range=[0,24]")
    assert g.run_name == "smoke-sigreg-none-cgate-s0" and list(g.predictor.contact_gate.body_range) == [0, 24]


def test_eval_reader_picks_up_the_body_block(smoke_cfg):
    cfg = smoke_cfg(*BODY, "streams.slow.enabled=true")
    blocks = stream_blocks(OmegaConf.to_container(cfg.streams, resolve=True), cfg.embed_dim)
    assert set(blocks) == {"slow", "body"}
    np.testing.assert_array_equal(blocks["body"], np.arange(cfg.embed_dim - 72, cfg.embed_dim - 48))


# --- body targets from the recording --------------------------------------------------------------


def make_body_h5(path, ep_lens=(37, 50, 23, 64), seed=1):
    make_h5(path, ep_lens)
    rng = np.random.default_rng(seed)
    n = sum(ep_lens)
    with h5py.File(path, "a") as f:
        f.create_dataset("proprio_effector_pos", data=rng.normal(size=(n, 3)) * [0.1, 0.2, 0.05] + [0.4, 0, 0.1])
        f.create_dataset("proprio_effector_yaw", data=rng.uniform(-np.pi, np.pi, size=(n, 1)))
        f.create_dataset("proprio_gripper_opening", data=rng.uniform(0, 1, size=(n, 1)))
        f.create_dataset("proprio_gripper_contact", data=np.clip(rng.normal(0.2, 0.4, size=(n, 1)), 0, 1))
    return path


@pytest.mark.parametrize("reader", ["frames", "swm"])
def test_body_targets_shapes_and_rows(tmp_path, reader):
    path = make_body_h5(tmp_path / "b.h5")
    fs = 3
    cfg = load_config([SMOKE, f"data.dataset.name={path}", f"data.dataset.frameskip={fs}",
                       "data.dataset.keys_to_load=[pixels,action,proprio]", "data.dataset.keys_to_cache=[action]",
                       f"data.reader={reader}", "img_size=32", *BODY])
    ds = load_dataset(cfg)
    assert isinstance(ds, BodyClips)
    with h5py.File(path) as f:
        raw = body_features(f["proprio_effector_pos"][:], f["proprio_effector_yaw"][:],
                            f["proprio_gripper_opening"][:], f["proprio_gripper_contact"][:])
        contact = f["proprio_gripper_contact"][:, 0]
        off = f["ep_offset"][:]
    std = (raw - raw.mean(0)) / raw.std(0)
    T = cfg.history_size + cfg.num_preds
    for i in (0, 5, len(ds) - 1):
        item = ds[i]
        assert item["body"].shape == (T, len(FEATURES)) == (T, 7) and item["contact"].shape == (T,)
        ep, start = ds.clip_indices[i]
        rows = off[ep] + start + fs * np.arange(T)
        np.testing.assert_allclose(item["body"].numpy(), std[rows], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(item["contact"].numpy(), contact[rows], rtol=1e-6)
        assert "pixels" in item and "action" in item
    # the off path does not wrap
    plain = load_dataset(load_config([SMOKE, f"data.dataset.name={path}", f"data.dataset.frameskip={fs}",
                                      "data.dataset.keys_to_load=[pixels,action,proprio]",
                                      "data.dataset.keys_to_cache=[action]", f"data.reader={reader}", "img_size=32"]))
    assert not isinstance(plain, BodyClips) and "body" not in plain[0]


def test_missing_proprio_columns_are_refused(tmp_path):
    path = make_h5(tmp_path / "plain.h5")
    cfg = load_config([SMOKE, f"data.dataset.name={path}", "data.dataset.frameskip=3",
                       "data.dataset.keys_to_load=[pixels,action,proprio]", "data.dataset.keys_to_cache=[action]",
                       "img_size=32", *BODY])
    with pytest.raises(ValueError, match="proprio columns"):
        load_dataset(cfg)


# --- the body term --------------------------------------------------------------------------------


def test_body_term_touches_only_its_block():
    B, T, D, A = 6, 4, 16, 10
    emb = torch.randn(B, T, D, requires_grad=True)
    act_emb = torch.randn(B, T, D, requires_grad=True)
    pred = torch.randn(B, 3, D, requires_grad=True)
    fwd = Forward(emb, act_emb, torch.randn(B, T, A), emb[:, :3], act_emb[:, :3], pred, emb[:, 1:])
    fwd.extra["body"] = torch.randn(B, T, 7)
    term = BodyTerm(4, 10, A, weight=1.0, readout_frac=0.25, hidden=16)
    out = term(None, fwd)
    out["loss"].backward()
    g = emb.grad.abs().sum(dim=(0, 1))
    assert (g[4:10] > 0).all() and g[:4].sum() == 0 and g[10:].sum() == 0
    assert act_emb.grad is None and pred.grad is None               # action encoder, predictor: nothing
    assert {"fwd_mse", "readout_mse", "stay_mse", "fwd_mse_pos", "fwd_mse_contact"} <= set(out)
    with pytest.raises(ValueError, match="body targets"):
        term(None, Forward(emb, act_emb, torch.randn(B, T, A), None, None, None, None))


def test_body_forward_model_learns_from_the_block():
    """Synthetic: the block holds the body state (mixed); next state = state + action. The term's heads fit it."""
    g = torch.Generator().manual_seed(0)
    B, T, k, A = 256, 4, 8, 7
    s0 = torch.randn(B, 1, 7, generator=g)
    act = 0.5 * torch.randn(B, T, A, generator=g)
    states = torch.cat([s0, s0 + act[:, :-1].cumsum(1)], 1)                   # (B, T, 7)
    mix = torch.randn(7, k, generator=g)
    emb = states @ mix
    term = BodyTerm(0, k, A, weight=1.0, readout_frac=0.25, hidden=64)
    opt = torch.optim.Adam(term.parameters(), lr=1e-2)
    fwd = Forward(emb, None, act, None, None, None, None, extra={"body": states})
    for _ in range(400):
        out = term(None, fwd)
        opt.zero_grad(); out["loss"].backward(); opt.step()
    assert float(out["fwd_mse"]) < 0.05 * float(out["stay_mse"]) and float(out["readout_mse"]) < 0.1  # targets ~1 unexplained


# --- the gate -------------------------------------------------------------------------------------


def _gated(smoke_cfg, *extra):
    cfg = smoke_cfg(*GATE, *extra)
    torch.manual_seed(0)
    m = build_model(model_config(cfg, 2)).eval()
    assert isinstance(m, GatedJEPA)
    return cfg, m


def test_gate_open_is_the_plain_predictor_and_shut_keeps_the_world(smoke_cfg):
    cfg, m = _gated(smoke_cfg)
    plain = build_model(OmegaConf.create(plain_config(model_config(cfg, 2)))).eval()
    missing, unexpected = plain.load_state_dict(m.state_dict(), strict=False)
    assert not missing and all(k.startswith("contact_head.") for k in unexpected)
    B, H, D = 5, cfg.history_size, cfg.embed_dim
    emb, act = torch.randn(B, H, D), torch.randn(B, H, D)
    lo, hi = cfg.predictor.contact_gate.body_range
    with torch.no_grad():
        ref = plain.predict(emb, act)
        m.contact_head[-1].bias.fill_(1e4)                        # g = 1 exactly
        torch.testing.assert_close(m.predict(emb, act), ref, rtol=1e-6, atol=1e-6)
        m.contact_head[-1].bias.fill_(-1e4)                       # g = 0: the world stays, the body moves
        shut = m.predict(emb, act)
        torch.testing.assert_close(shut[..., lo:hi], ref[..., lo:hi], rtol=0, atol=0)
        torch.testing.assert_close(shut[..., :lo], emb[..., :lo], rtol=0, atol=0)
        torch.testing.assert_close(shut[..., hi:], emb[..., hi:], rtol=0, atol=0)
    # starts open: init_bias 4 and zero last-layer weights -> g = sigmoid(4) everywhere
    _, fresh = _gated(smoke_cfg)
    g = torch.sigmoid(fresh.contact_logit(emb, act))
    torch.testing.assert_close(g, torch.full_like(g, float(torch.sigmoid(torch.tensor(4.0)))))


@pytest.mark.parametrize("detach", [True, False])
def test_gate_gradient(smoke_cfg, fake, detach):
    """detach_gate: the prediction loss never reaches the contact head; the BCE always does."""
    cfg, m = _gated(smoke_cfg, f"predictor.contact_gate.detach_gate={str(detach).lower()}")
    m.train()
    torch.nn.init.normal_(m.contact_head[-1].weight)  # off the zero init, so gradients are not trivially 0
    batch = next(iter(fake(body=True).train))
    fwd, pred_loss = jepa_forward(m, batch, cfg)
    head = list(m.contact_head.parameters())
    gp = torch.autograd.grad(pred_loss, head, retain_graph=True, allow_unused=True)
    assert all(x is None or x.abs().sum() == 0 for x in gp) == detach
    out = ContactTerm(1.0)(m, fwd)
    gb = torch.autograd.grad(out["loss"], head, allow_unused=True)
    assert all(x is not None and x.abs().sum() > 0 for x in gb)
    assert {"bce", "gate_mean", "gate_shut", "contact_rate", "gate_contact_corr"} <= set(out)


def test_checkpoint_reloads_with_the_gate_in_the_planner_loader(smoke_cfg, fake, tmp_path):
    """stable_worldmodel's load_pretrained (what cube_planning.py uses) rebuilds the GatedJEPA from config.json."""
    from stable_worldmodel.wm.utils import load_pretrained

    cfg = smoke_cfg(*GATE, "trainer.max_steps=2")
    tr = Trainer(cfg, data=fake(body=True), run_dir=tmp_path)
    tr.fit()
    ck = tmp_path / "checkpoints"
    conf = json.loads((ck / "config.json").read_text())
    assert conf["_target_"] == "jepa_research.contact_gate.GatedJEPA" and conf["body_range"] == list(cfg.streams.body.range)
    loaded = load_pretrained(str(ck / "weights_epoch_1.pt")).eval()
    assert isinstance(loaded, GatedJEPA) and loaded.body_range == tuple(cfg.streams.body.range)
    tr.model.eval()
    emb, act = torch.randn(3, cfg.history_size, cfg.embed_dim), torch.randn(3, cfg.history_size, cfg.embed_dim)
    with torch.no_grad():
        torch.testing.assert_close(loaded.predict(emb, act), tr.model.predict(emb, act))
        # and the planner's rollout goes through the gate: a shut gate freezes the world dims
        loaded.contact_head[-1].bias.fill_(-1e4)
        info = {"pixels": torch.randn(2, 1, cfg.history_size, 3, cfg.img_size, cfg.img_size)}
        acts = torch.randn(2, 1, cfg.history_size + 2, 10)
        out = loaded.rollout(info, acts, history_size=cfg.history_size)["predicted_emb"][:, 0]  # (2, H+3, D)
    lo, hi = cfg.streams.body.range
    world = torch.cat([out[..., :lo], out[..., hi:]], -1)
    torch.testing.assert_close(world[:, cfg.history_size:], world[:, cfg.history_size - 1 : cfg.history_size].expand_as(world[:, cfg.history_size:]))


def test_rollout_dream_goes_through_the_gate(smoke_cfg):
    """rollout.k > 1 dreams with sleep.dream -> model.predict: a shut gate freezes the world dims there too."""
    from jepa_research.sleep import dream

    cfg, m = _gated(smoke_cfg, "rollout.k=3")
    H, D = cfg.history_size, cfg.embed_dim
    z, a = torch.randn(2, H + 3, D), torch.randn(2, H + 3, D)
    lo, hi = cfg.predictor.contact_gate.body_range
    with torch.no_grad():
        m.contact_head[-1].bias.fill_(-1e4)
        guess = dream(m, z, a, H, 3)                                     # (2, 3, D)
    for j in range(3):
        torch.testing.assert_close(guess[:, j, :lo], z[:, H - 1, :lo], rtol=0, atol=0)
        torch.testing.assert_close(guess[:, j, hi:], z[:, H - 1, hi:], rtol=0, atol=0)
    assert not torch.allclose(guess[:, 0, lo:hi], z[:, H - 1, lo:hi])


# --- tiny CPU training, each switch on --------------------------------------------------------------


@pytest.mark.parametrize("over", [BODY, GATE, (*BODY, "aux_loss=idm"), (*GATE, "aux_loss=idm"),
                                  (*GATE, "rollout.k=2")])
def test_training_smoke(over, smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg(*over, "trainer.max_steps=4", "trainer.log_every=2")
    k = int(cfg.rollout.k)
    Trainer(cfg, data=fake(body=True, t=cfg.history_size + k), run_dir=tmp_path).fit()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert len(rows) == 2 and all(np.isfinite(float(r["loss"])) for r in rows)
    r = rows[-1]
    if cfg.streams.body.enabled:
        assert float(r["body/fwd_mse"]) > 0 and 1 <= float(r["body/eff_rank"]) <= 24
    if cfg.predictor.contact_gate.enabled:
        assert 0 < float(r["cgate/gate_mean"]) < 1 and float(r["cgate/bce"]) > 0
    val = list(csv.DictReader(open(tmp_path / "val.csv")))
    assert ("body/fwd_mse" in val[0]) == bool(cfg.streams.body.enabled)


def test_model_class_swaps_refuse_each_other():
    """Fovea, the contact gate and the ring each build their own JEPA subclass: two at once is an error, not a silent pick."""
    import pytest

    from jepa_research.lewm import REPO_ROOT, model_config
    from jepa_research.train import load_config

    cube = str(REPO_ROOT / "configs" / "cube.yaml")
    gate = ["streams.body.enabled=true", "predictor.contact_gate.enabled=true"]
    ring = ["streams.ring.enabled=true"]
    fovea = ["data.fovea.enabled=true"]
    for one in (gate, ring, fovea):
        model_config(load_config([cube, *one]), action_dim=5)  # each alone builds its config
    for a, b in ((gate, fovea), (ring, fovea)):
        with pytest.raises(ValueError, match="own model class"):
            model_config(load_config([cube, *a, *b]), action_dim=5)


# --- review fixes (2026-12-18): eval path, detach_inputs, NaN targets ------------------------------


def test_body_clips_delegate_what_the_eval_reads(tmp_path):
    """evaluation.clip_states calls dataset.frame_rows: the body wrapper must pass it (and the rest) through."""
    from jepa_research import evaluation as ev

    path = make_body_h5(tmp_path / "b.h5")
    with h5py.File(path, "a") as f:  # clip_states needs the cube columns
        n = len(f["pixels"])
        f.create_dataset("privileged_block_0_pos", data=np.arange(3 * n, dtype=np.float32).reshape(n, 3))
        f.create_dataset("privileged_block_0_yaw", data=np.zeros((n, 1), np.float32))
    cfg = load_config([SMOKE, f"data.dataset.name={path}", "data.dataset.frameskip=3",
                       "data.dataset.keys_to_load=[pixels,action,proprio]", "data.dataset.keys_to_cache=[action]",
                       "img_size=32", *BODY])
    ds = load_dataset(cfg)
    assert isinstance(ds, BodyClips)
    for i in (0, 7):
        assert list(ds.frame_rows(i)) == list(ds.rows(i)) == list(ds.dataset.frame_rows(i))
    assert ds.pixel_keys == ds.dataset.pixel_keys and ds.base is ds.dataset.base
    with pytest.raises(AttributeError):
        ds.no_such_attribute
    import pickle

    assert len(pickle.loads(pickle.dumps(ds))) == len(ds)  # DataLoader workers pickle it
    pos, _ = ev.clip_states(ds, np.array([0, 3]), path)
    assert pos.shape == (2, cfg.history_size + cfg.num_preds, 3)


def test_eval_run_end_to_end_with_body_and_gate(smoke_cfg, tmp_path):
    """scripts/eval_run.py on a tiny -body-cgate run: probes, block probes, drift and physical drift.
    (Planning needs a GPU and MuJoCo; its loader is covered by the load_pretrained test above.)"""
    import subprocess
    import sys

    from jepa_research.lewm import REPO_ROOT
    from test_eval import make_cube_like_h5

    h5 = make_cube_like_h5(tmp_path / "cube_like.h5")
    rng = np.random.default_rng(3)
    with h5py.File(h5, "a") as f:
        n = len(f["pixels"])
        f.create_dataset("proprio_effector_pos", data=rng.normal(size=(n, 3)).astype(np.float32))
        f.create_dataset("proprio_effector_yaw", data=rng.uniform(-3, 3, size=(n, 1)).astype(np.float32))
        f.create_dataset("proprio_gripper_opening", data=rng.uniform(0, 1, size=(n, 1)).astype(np.float32))
        f.create_dataset("proprio_gripper_contact", data=(rng.uniform(size=(n, 1)) > 0.7).astype(np.float32))
    cfg = smoke_cfg(f"data.dataset.name={h5}", "data.dataset.frameskip=3", "img_size=32",
                    "data.dataset.keys_to_load=[pixels,action,observation]",
                    "data.dataset.keys_to_cache=[action,observation]", "data.train_split=0.5",
                    *GATE, "aux_loss=idm", "trainer.max_steps=2", "run_name=cube-sigreg-idm-body-cgate-s0")
    run = tmp_path / cfg.run_name
    Trainer(cfg, run_dir=run).fit()  # real data path: BodyClips in train and val
    assert json.loads((run / "checkpoints/config.json").read_text())["_target_"].endswith("GatedJEPA")
    out = tmp_path / "eval"
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/eval_run.py"), "--run", str(run), "--out", str(out),
                          "--skip-planning", "--probe-episodes", "4", "--probe-stride", "3", "--probe-readers", "linear",
                          "--drift-clips", "16", "--drift-k", "3", "--drift-batch", "8", "--device", "cpu"],
                         capture_output=True, text=True, cwd=REPO_ROOT)
    assert res.returncode == 0, res.stderr[-3000:]
    m = json.loads((out / cfg.run_name / "metrics.json").read_text())["metrics"]
    assert {"probe_block/body/dims", "probe_block/body_rest/cube_pos_mean/linear", "drift/k3/model",
            "pdrift/k3/pos_cm/model"} <= set(m)
    assert m["probe_block/body/dims"] == 24 and all(np.isfinite(v) for v in m.values())


@pytest.mark.parametrize("detach", [False, True])
def test_contact_bce_reaches_the_note_unless_detach_inputs(smoke_cfg, fake, detach):
    cfg, m = _gated(smoke_cfg, f"predictor.contact_gate.detach_inputs={str(detach).lower()}")
    m.train()
    torch.nn.init.normal_(m.contact_head[-1].weight)
    from jepa_research.regularizers.body import build_contact

    (term,) = build_contact(cfg)
    assert term.detach_inputs is detach
    fwd, _ = jepa_forward(m, next(iter(fake(body=True).train)), cfg)
    term(m, fwd)["loss"].backward()
    def touched(mod):
        return any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
    assert touched(m.contact_head)                                 # the gate head always learns
    for part in (m.encoder, m.projector, m.action_encoder):        # the note only when not detached
        assert touched(part) is (not detach)
    assert not touched(m.predictor)                                # never the predictor


def test_detach_inputs_defaults_off_and_does_not_change_the_saved_model(smoke_cfg):
    a, b = smoke_cfg(*GATE), smoke_cfg(*GATE, "predictor.contact_gate.detach_inputs=true")
    assert a.predictor.contact_gate.detach_inputs is False
    assert a.run_name == b.run_name and model_config(a, 2) == model_config(b, 2)


def test_nan_body_rows_are_skipped_not_spread():
    from jepa_research.regularizers.body import masked_mse

    torch.manual_seed(0)
    B, T, D, A = 4, 4, 16, 10
    emb = torch.randn(B, T, D, requires_grad=True)
    body = torch.randn(B, T, 7)
    act = torch.randn(B, T, A)
    term = BodyTerm(4, 10, A, weight=1.0, readout_frac=0.25, hidden=16)
    clean = term(None, Forward(emb, None, act, None, None, None, None, extra={"body": body}))
    bad = body.clone()
    bad[1, 2] = float("nan")                      # one broken proprio row
    out = term(None, Forward(emb, None, act, None, None, None, None, extra={"body": bad}))
    assert torch.isfinite(out["loss"]) and all(torch.isfinite(v).all() for v in out.values())
    out["loss"].backward()
    assert torch.isfinite(emb.grad).all()
    assert float(out["nan_frac"]) == pytest.approx(7 / (B * T * 7)) and float(clean["nan_frac"]) == 0
    # the masked loss equals the loss over the finite entries alone
    g, t = torch.randn(3, 5), torch.randn(3, 5)
    t2 = t.clone(); t2[0, 1] = float("nan")
    ok = torch.isfinite(t2)
    torch.testing.assert_close(masked_mse(g, t2), (g[ok] - t2[ok]).pow(2).mean())
    torch.testing.assert_close(masked_mse(g, t), (g - t).pow(2).mean())
    assert float(masked_mse(g, torch.full_like(t, float("nan")))) == 0.0


def test_nan_proprio_rows_reach_training_as_nan_and_the_loss_stays_finite(tmp_path):
    path = make_body_h5(tmp_path / "b.h5")
    with h5py.File(path, "a") as f:
        p = f["proprio_effector_pos"][:]
        p[5:40] = np.nan
        f["proprio_effector_pos"][:] = p
        c = f["proprio_gripper_contact"][:]
        c[5:40] = np.nan
        f["proprio_gripper_contact"][:] = c
    cfg = load_config([SMOKE, f"data.dataset.name={path}", "data.dataset.frameskip=3",
                       "data.dataset.keys_to_load=[pixels,action,proprio]", "data.dataset.keys_to_cache=[action]",
                       "img_size=32", *GATE, "trainer.max_steps=3", "data.train_split=0.75"])
    ds = load_dataset(cfg)
    assert not torch.isfinite(ds[2]["body"]).all() and torch.isfinite(ds[2]["contact"]).all()  # contact -> 0
    tr = Trainer(cfg, run_dir=tmp_path / "run")
    tr.fit()
    rows = list(csv.DictReader(open(tmp_path / "run" / "train.csv")))
    assert all(np.isfinite(float(r["loss"])) for r in rows)
