"""SUR on inputs where we know the right answer (brief Section 5)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from jepa_research.lewm import build_model, model_config
from jepa_research.regularizers.base import Forward
from jepa_research.regularizers.sur import SURTerm, build_sur, dream
from jepa_research.train import Trainer, load_config


class LinearDream(nn.Module):
    """A toy world model whose next note is z_last @ W + a_last. Column i of W is
    exactly slot i's effect, so we know every r_i in closed form."""

    def __init__(self, W: torch.Tensor):
        super().__init__()
        self.W = nn.Parameter(W.clone())
        self.predictor, self.pred_proj, self.action_encoder = nn.Identity(), nn.Identity(), nn.Identity()

    def predict(self, emb, act_emb):
        return emb @ self.W + act_emb  # (B, H, D): position t predicts t+1


def toy_fwd(B=256, H=3, T=4, D=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(B, T, D, generator=g)
    act = 0.1 * torch.randn(B, T, D, generator=g)
    return Forward(emb, act, None, emb[:, :H], act[:, :H], emb[:, 1:], emb[:, 1:])


def tiny_lewm(seed=0):
    torch.manual_seed(seed)
    cfg = load_config([str(__import__("pathlib").Path(__file__).parents[1] / "configs" / "smoke.yaml")])
    return build_model(model_config(cfg, 2)), cfg.embed_dim


# --- the hard rule: thresholds never get gradients -------------------------------


def test_thresholds_and_lambdas_are_buffers_not_parameters():
    t = SURTerm(6, [1, 2], m=0.3, g_max=1.5)
    params = dict(t.named_parameters())
    buffers = dict(t.named_buffers())
    for name in ("m", "g_max", "lambda_f", "lambda_c"):
        assert name not in params and name in buffers
        assert not buffers[name].requires_grad


def test_training_never_moves_thresholds():
    model = LinearDream(torch.eye(6))
    t = SURTerm(6, [1, 2], n_slots=6, batch_subset=None, m=5.0, g_max=0.5)
    opt = torch.optim.SGD([*model.parameters(), *t.parameters()], lr=0.1)
    for _ in range(5):
        out = t(model, toy_fwd())
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        t.after_step(0)
    assert t.m.item() == 5.0 and t.g_max.item() == 0.5


# --- the measurement is right ------------------------------------------------------


def test_effect_matches_closed_form_on_a_linear_dream():
    # z_next = z @ W: nudging slot i by sigma_i moves the 1-step future by sigma_i * ||W[i, :]||
    D = 6
    W = torch.diag(torch.tensor([1.0, 0.5, 0.0, 2.0, 1.0, 1.0]))
    model, fwd = LinearDream(W), toy_fwd(D=D)
    t = SURTerm(D, [1], n_slots=D, batch_subset=None, m=0.0)
    slots = torch.arange(D)
    r, base, scale, sigma = t.slot_effects(model, fwd.ctx_emb, fwd.act_emb, slots)
    expected = sigma * W.norm(dim=1) / scale[0]
    torch.testing.assert_close(r[:, 0], expected, rtol=1e-4, atol=1e-6)
    assert r[2, 0] == 0                                  # the dead slot reads as dead


def test_jvp_agrees_with_actually_nudging_the_real_predictor():
    model, D = tiny_lewm()
    fwd = toy_fwd(B=16, D=D)
    t = SURTerm(D, [1, 2], n_slots=4, batch_subset=None, m=0.1, check_every=1)
    out = t(model, fwd)
    assert out["jvp_gap"] < 0.05                         # first-order estimate within 5%


def test_growth_ratio_sees_snowballing():
    # W = 2I doubles every nudge each dream step: r(2) / r(1) ~ 2 (spread grows too, so a bit less)
    D = 4
    calm = SURTerm(D, [1, 2], n_slots=D, batch_subset=None, m=0.0, g_max=1.0)
    out_calm = calm(LinearDream(0.5 * torch.eye(D)), toy_fwd(D=D))
    out_wild = calm(LinearDream(torch.diag(torch.tensor([0.5, 0.5, 0.5, 3.0]))), toy_fwd(D=D))
    assert out_calm["grow"] == 0
    assert out_wild["grow"] > 0


# --- the penalties do what they should -------------------------------------------


def test_no_penalty_when_every_slot_is_healthy():
    t = SURTerm(6, [1, 2], n_slots=6, batch_subset=None, m=0.01, g_max=10.0)
    out = t(LinearDream(torch.eye(6)), toy_fwd())
    assert out["loss"] == 0 and out["frac_below_m"] == 0


def test_dead_slot_gets_pushed_up():
    D = 6
    W = torch.eye(D)
    W[2, 2] = 1e-3                                        # slot 2 does almost nothing
    # (exactly 0 would give no gradient: ||x|| has no slope at x = 0; see sur.py)
    model = LinearDream(W)
    t = SURTerm(D, [1], n_slots=D, batch_subset=None, m=0.3)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    fwd = toy_fwd(D=D)
    r0 = t.slot_effects(model, fwd.ctx_emb, fwd.act_emb, torch.tensor([2]))[0].item()
    for _ in range(50):
        out = t(model, fwd)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    r1 = t.slot_effects(model, fwd.ctx_emb, fwd.act_emb, torch.tensor([2]))[0].item()
    assert r0 < 0.01 and r1 > 0.2


def test_lambda_climbs_only_while_violated_and_never_goes_negative():
    t = SURTerm(6, [1], n_slots=6, batch_subset=None, m=100.0, lambda_init=1.0, lambda_lr=0.1)
    t(LinearDream(torch.eye(6)), toy_fwd())
    t.after_step(1)
    assert t.lambda_f > 1.0                               # far below the floor -> weight goes up
    ok = SURTerm(6, [1], n_slots=6, batch_subset=None, m=0.0, lambda_init=0.0, lambda_lr=0.1)
    ok(LinearDream(torch.eye(6)), toy_fwd())
    ok.after_step(1)
    assert ok.lambda_f == 0.0


def test_lambda_comes_back_down_once_constraint_is_comfortably_met():
    t = SURTerm(6, [1], n_slots=6, batch_subset=None, m=0.01, lambda_init=1.0, lambda_lr=0.1)
    for s in range(5):
        t(LinearDream(torch.eye(6)), toy_fwd())           # every r_i ~ 0.4, far above m
        t.after_step(s)
    assert t.lambda_f < 1.0


def test_noise_mode_sets_m_from_prediction_error():
    t = SURTerm(6, [1], n_slots=6, batch_subset=None, m="noise")
    fwd = toy_fwd()
    t(LinearDream(torch.eye(6)), fwd)
    assert torch.isfinite(t.m) and t.m > 0


def test_horizon_longer_than_clip_is_refused():
    t = SURTerm(6, [1, 3], m=0.1)                         # 3 steps needs 3 + 2 = 5 frames
    with pytest.raises(ValueError, match="num_preds"):
        t(LinearDream(torch.eye(6)), toy_fwd(T=4))


def test_eval_mode_is_restored():
    model, D = tiny_lewm()
    model.train()
    SURTerm(D, [1, 2], n_slots=2, m=0.1)(model, toy_fwd(B=8, D=D))
    assert model.predictor.training and model.pred_proj.training


def test_dream_matches_lewm_rollout_order():
    # step 2 must see [z1, z2, zhat3] with actions [a1, a2, a3]
    D = 3
    model = LinearDream(torch.eye(D))
    fwd = toy_fwd(D=D)
    p1, p2 = dream(model, fwd.ctx_emb, fwd.act_emb, [1, 2])
    torch.testing.assert_close(p1, fwd.ctx_emb[:, -1] + fwd.act_emb[:, 2])
    torch.testing.assert_close(p2, p1 + fwd.act_emb[:, 3])


# --- wiring --------------------------------------------------------------------------


def test_off_by_default_and_on_by_switch(smoke_cfg):
    assert build_sur(smoke_cfg()) == []
    assert len(build_sur(smoke_cfg("sur.enabled=true"))) == 1
    assert smoke_cfg("sur.enabled=true").run_name.endswith("-sur-s0")


def test_training_with_sur_runs_and_logs(smoke_cfg, fake, tmp_path):
    tr = Trainer(smoke_cfg("sur.enabled=true", "sur.m=0.5", "sur.check_every=1"), data=fake(), run_dir=tmp_path)
    logs = tr.train_step(tr.to_device(next(iter(tr.data.train))))
    for k in ("sur/loss", "sur/r_mean", "sur/lambda_f", "sur/jvp_gap"):
        assert k in logs
    assert torch.isfinite(logs["loss"])


def test_log_columns_are_the_same_every_step_and_training_survives_a_late_check(smoke_cfg, fake, tmp_path):
    # regression: jvp_gap used to appear only on check steps, and the CSV logger rejects new columns
    cfg = smoke_cfg("sur.enabled=true", "sur.check_every=3", "trainer.max_steps=6", "trainer.log_every=1")
    summary = Trainer(cfg, data=fake(), run_dir=tmp_path).fit()
    rows = list(__import__("csv").DictReader(open(tmp_path / "train.csv")))
    assert len(rows) == 6 and "sur/jvp_gap" in rows[0]
    gaps = [float(r["sur/jvp_gap"]) for r in rows]
    assert sum(g == g for g in gaps) == 2                 # real numbers on steps 3 and 6, NaN elsewhere
    assert summary is not None


def test_validation_does_not_touch_sur_state():
    t = SURTerm(6, [1, 2], n_slots=3, batch_subset=None, m="noise", g_max=1.0, check_every=1)
    model, fwd = LinearDream(torch.eye(6)), toy_fwd()
    t(model, fwd); t.after_step(1)
    before = (t.m.clone(), t.lambda_f.clone(), t.lambda_c.clone(), t._calls, t.gen.get_state().clone(), t._viol)
    t.eval()
    with torch.no_grad():
        out = t(model, toy_fwd(seed=5))
    t.after_step(2) if False else None
    assert "jvp_gap" not in out
    assert torch.equal(t.m, before[0]) and t._calls == before[3] and t._viol is before[5]
    assert torch.equal(t.gen.get_state(), before[4])


def test_noise_floor_is_one_slots_share_and_attainable():
    # equal, independent slots: every r_i = 1/sqrt(D). The floor must sit below that,
    # otherwise no model could ever satisfy it (the first version of m did not).
    D = 64
    model = LinearDream(torch.eye(D))
    fwd = toy_fwd(B=1024, D=D)
    pred = model.predict(fwd.ctx_emb, fwd.ctx_act)
    fwd.tgt_emb = pred + 0.3 * torch.randn_like(pred)     # a model that predicts well, with some error
    t = SURTerm(D, [1], n_slots=D, batch_subset=None, m="noise")
    out = t(model, fwd)
    assert 0 < t.m < D**-0.5
    assert out["frac_below_m"] == 0
    assert out["r_mean"] < t.m * D**0.5                   # the old whole-error threshold: nothing could pass


def test_noise_floor_never_exceeds_the_equal_share_even_for_a_bad_model():
    D = 64
    t = SURTerm(D, [1], n_slots=D, batch_subset=None, m="noise")
    t(LinearDream(torch.eye(D)), toy_fwd(B=256, D=D))     # random targets: error > spread
    assert t.m <= D**-0.5 + 1e-6


def test_relative_floor_strength_does_not_depend_on_the_size_of_m():
    # same model, a slot at half its floor: the penalty must be 0.25 whether m is big or tiny
    D = 8
    fwd = toy_fwd(B=512, D=D)
    model = LinearDream(torch.eye(D))
    t0 = SURTerm(D, [1], n_slots=D, batch_subset=None, m=0.0)
    r = t0(model, fwd)["r_mean"].item()
    for floor, expect_same in (("relative", True), ("absolute", False)):
        out = SURTerm(D, [1], n_slots=D, batch_subset=None, m=2 * r, floor=floor, lambda_init=1.0)(model, fwd)
        if expect_same:
            assert abs(out["floor"].item() - 0.25) < 0.05
        else:
            assert out["floor"].item() < 0.25 * (2 * r) ** 2 * 1.5   # shrinks with m^2


def test_relative_lambda_signal_is_bounded_per_slot():
    D = 8
    W = torch.eye(D); W[0, 0] = 50.0                       # one huge slot
    t = SURTerm(D, [1], n_slots=D, batch_subset=None, m=0.05, floor="relative")
    t.train(); t(LinearDream(W), toy_fwd(B=256, D=D))
    assert -1.0 <= t._viol[0].item() <= 1.0


# --- lambda_f: leaky hinge (2026-12-17), so strong slots can't hide weak ones -----------


def few_dead(D=8):
    # like Cube: a minority of weak slots among slots far above the floor
    W = torch.eye(D) * 5.0
    W[:2, :2] *= 1e-3                                       # 2 of 8 nearly dead
    return LinearDream(W)


def test_strong_slots_cannot_hide_weak_ones():
    D, fwd = 8, toy_fwd(B=256, D=8)
    r_strong = SURTerm(D, [1], n_slots=D, batch_subset=None, m=0.0)(few_dead(D), fwd)["r_mean"].item() * 2
    lams = {}
    for rule in ("signed", "leaky"):
        t = SURTerm(D, [1], n_slots=D, batch_subset=None, m=r_strong / 3, floor_lambda=rule,
                    lambda_lr=0.01, floor_lr=0.01, leak=1e-3)
        t.train()
        for s in range(200):
            t(few_dead(D), fwd)
            t.after_step(s)
        lams[rule] = t.lambda_f.item()
    assert lams["signed"] < 0.05  # 6 strong slots (-1 each) outvote 2 dead ones (+1 each): weight goes to 0
    assert lams["leaky"] > 1.0    # the dead slots keep the weight up


def test_leaky_lambda_is_bounded_and_settles():
    t = SURTerm(6, [1], n_slots=6, batch_subset=None, m=0.1, floor_lr=0.01, leak=1e-2)
    for v, expect in ((1.0, 1.0), (0.3, 0.3), (0.0, 0.0)):  # settles at floor_lr * v / leak
        for s in range(3000):
            t._viol = (torch.tensor(v), torch.tensor(0.0))
            t.after_step(s)
            assert t.lambda_f <= 1.0 + 1e-5                  # never above floor_lr / leak
        assert abs(t.lambda_f.item() - expect) < 1e-3


def test_signed_floor_rule_is_still_available():
    cfg = load_config([str(__import__("pathlib").Path(__file__).parents[1] / "configs" / "smoke.yaml"),
                       "sur.enabled=true", "sur.floor_lambda=signed"])
    assert build_sur(cfg)[0].floor_lambda == "signed"
    t = SURTerm(6, [1], n_slots=6, batch_subset=None, m=0.01, floor_lambda="signed", lambda_lr=0.1)
    t.train(); t(LinearDream(torch.eye(6)), toy_fwd())
    assert t._viol[0].item() < 0                            # signed: healthy slots give a negative signal


# --- sur.detach_notes: SUR may push only the predictor, never the encoder ------------------


def sur_grads(smoke_cfg, fake, tmp_path, *extra):
    """Gradients of the SUR term ALONE on one real batch: {param name: grad or None}."""
    from jepa_research.train import jepa_forward

    cfg = smoke_cfg("sur.enabled=true", "sur.m=0.5", "sur.check_every=0", *extra)
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path)
    batch = tr.to_device(next(iter(tr.data.train)))
    sur = next(t for t in tr.terms if t.name == "sur")
    fwd, _ = jepa_forward(tr.model, batch, cfg, tr.ema)
    fwd.terms = {t.name: t for t in tr.terms}
    tr.model.zero_grad(set_to_none=True)
    loss = sur(tr.model, fwd)["loss"]
    assert loss > 0  # m = 0.5 puts every slot below the floor, so there is a push to look at
    loss.backward()
    return {n: p.grad for n, p in tr.model.named_parameters()}, sur


def pushed(grads, prefix):
    return any(g is not None and g.abs().sum() > 0 for n, g in grads.items() if n.startswith(prefix))


def test_detached_notes_give_the_encoder_exactly_zero_gradient(smoke_cfg, fake, tmp_path):
    grads, sur = sur_grads(smoke_cfg, fake, tmp_path / "a", "sur.detach_notes=true")
    for n, g in grads.items():
        if n.startswith(("encoder.", "projector.")):
            assert g is None or (g == 0).all(), n
    assert pushed(grads, "predictor.")                     # the predictor is still pushed to use slots
    for b in (sur.m, sur.g_max, sur.lambda_f, sur.lambda_c):  # hard rule: thresholds get no gradient
        assert not b.requires_grad and b.grad is None
    # the default really does reach the encoder: this is the path the flag cuts
    grads, _ = sur_grads(smoke_cfg, fake, tmp_path / "b")
    assert pushed(grads, "encoder.") and pushed(grads, "projector.")


def test_detach_notes_run_name_and_default(smoke_cfg):
    assert smoke_cfg("sur.enabled=true").run_name.endswith("-sur-s0")
    assert smoke_cfg("sur.enabled=true", "sur.detach_notes=true").run_name.endswith("-surpred-s0")
    assert build_sur(smoke_cfg("sur.enabled=true"))[0].detach_notes is False


def test_train_csv_logs_batch_rank_on_logged_rows(smoke_cfg, fake, tmp_path):
    import csv

    cfg = smoke_cfg("trainer.max_steps=5", "trainer.log_every=2")
    Trainer(cfg, data=fake(), run_dir=tmp_path).fit()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert [int(r["step"]) for r in rows] == [2, 4, 5]
    D = cfg.embed_dim
    assert all(1 <= float(r["z_eff_rank_batch"]) <= D for r in rows)
