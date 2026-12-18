"""Evo (grounded fitness, selection, reset) on inputs where we know the right answer."""

from __future__ import annotations

import copy
import csv
import warnings

import pytest
import torch
from torch import nn

from jepa_research.regularizers import EvoTerm, Forward, StepContext, build_evo
from jepa_research.regularizers.aux import IDMHead, IDMTerm
from jepa_research.regularizers.evo import slot_entries
from jepa_research.regularizers.sur import spread
from jepa_research.train import Trainer

IDM_EVO = ("aux_loss=idm", "evo.enabled=true")
# judge everything unfit, at once: makes resets fire within a few smoke steps
TRIGGER = ("evo.min_skill=-1e9", "evo.noise_frac=1e6", "evo.patience=1", "evo.interval=1", "evo.stop_frac=1.0")


def linear_head(J_t, J_next):
    """A judge whose guess is z_t @ J_t + z_next @ J_next: its Jacobian is known exactly."""
    D, A = J_t.shape
    head = IDMHead(D, A)
    head.net = nn.Sequential(nn.Linear(2 * D, A, bias=False))
    head.net[0].weight.data = torch.cat([J_t, J_next]).T.clone()
    return head


def forward_record(emb, action, head):
    idm = IDMTerm(emb.size(-1), action.size(-1), 8, 1.0, 1.0)
    idm.head = head
    return Forward(emb, None, action, emb[:, :3], None, None, emb[:, 1:], terms={"idm": idm})


def trainer(smoke_cfg, fake, tmp_path, *extra):
    return Trainer(smoke_cfg(*IDM_EVO, *extra), data=fake(), run_dir=tmp_path)


def evo_of(tr):
    return next(t for t in tr.terms if t.name == "evo")


def ctx_of(tr, batch, step=1):
    return StepContext(step, tr.model, {t.name: t for t in tr.terms}, tr.opt, batch, tr.ema)


# --- fitness ------------------------------------------------------------------------


def test_fitness_matches_closed_form_on_a_linear_judge():
    D, A, N = 6, 3, 500
    g = torch.Generator().manual_seed(0)
    Jt, Jn = torch.randn(D, A, generator=g), torch.randn(D, A, generator=g)
    Jt[2] = Jn[2] = 0
    z, zn = torch.randn(N, D, generator=g) * torch.arange(1, D + 1), torch.randn(N, D, generator=g)
    a = torch.randn(N, A, generator=g)
    slots = torch.tensor([4, 2, 0, 1])
    f, err = EvoTerm(D, 100).slot_fitness(linear_head(Jt, Jn), z, zn, a, slots)
    sigma = torch.cat([z, zn]).std(0, unbiased=False)
    want = torch.maximum(Jt.norm(dim=1), Jn.norm(dim=1)) * sigma / spread(a)
    torch.testing.assert_close(f, want[slots], rtol=1e-4, atol=1e-6)
    assert f[1] == 0
    want_err = (z @ Jt + zn @ Jn - a).pow(2).sum(1).mean().sqrt() / spread(a)
    torch.testing.assert_close(err, want_err)


def test_slot_that_carries_the_action_as_a_change_is_fit():
    # a = z_next[0] - z_t[0]: nudging both notes together would cancel to exactly 0
    D = 4
    J = torch.zeros(D, 1)
    J[0] = 1.0
    z, zn = torch.randn(300, D), torch.randn(300, D)
    f, err = EvoTerm(D, 100).slot_fitness(linear_head(-J, J), z, zn, (zn - z)[:, :1], torch.arange(D))
    assert f[0] > 0.5 and (f[1:] == 0).all() and err < 1e-5


def test_fitness_matches_finite_difference_on_the_real_tiny_model(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path)
    evo, head = evo_of(tr), next(t for t in tr.terms if t.name == "idm").head.double()
    batch = tr.to_device(next(iter(tr.data.train)))
    with torch.no_grad():
        emb = tr.model.encode(dict(batch))["emb"].double()
    z, zn, a = emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1), batch["action"][:, :-1].flatten(0, 1).double()
    slots = torch.tensor([0, 7, 100])
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        f, _ = evo.slot_fitness(head, z, zn, a, slots)
    finally:
        torch.set_default_dtype(prev)
    sigma, h = torch.cat([z, zn]).std(0, unbiased=False), 1e-5
    for k, i in enumerate(slots.tolist()):
        d = torch.zeros_like(z)
        d[:, i] = sigma[i] * h
        moved = [(head(z + d, zn) - head(z - d, zn)), (head(z, zn + d) - head(z, zn - d))]
        fd = max((m / (2 * h)).norm(dim=1).mean() for m in moved) / spread(a)
        torch.testing.assert_close(f[k], fd, rtol=1e-5, atol=1e-9)


def test_trained_judge_separates_planted_useful_and_useless_slots():
    """The whole selection loop with a really trained head: slots 0-3 carry the
    action, 4-15 are pure noise. Only noise slots may run out of patience."""
    torch.manual_seed(0)
    D, A = 16, 4
    head = IDMHead(D, A, 64)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3)
    evo = EvoTerm(D, 10_000, n_slots=8, batch_subset=None, patience=200, seed=0)
    untrained_picks = None
    for step in range(1200):
        emb = torch.randn(64, 4, D)
        act = torch.zeros(64, 4, A)
        act[:, :3] = (emb[:, 1:, :A] - emb[:, :-1, :A]) / 2**0.5 + 0.3 * torch.randn(64, 3, A)
        fwd = forward_record(emb, act, head)
        evo(None, fwd)
        if step == 10:
            untrained_picks = evo.unfit_steps.max().item()
        loss = (head(emb[:, :-1], emb[:, 1:]) - act[:, :3]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert untrained_picks == 0                            # incompetent judge: nobody is on notice
    assert evo.skill() > 0.5
    assert evo.fitness[:A].min() > 3 * evo.fitness[A:].max()
    unfit = set((evo.unfit_steps >= evo.patience).nonzero().flatten().tolist())
    assert unfit and unfit <= set(range(A, D))


# --- selection rules ------------------------------------------------------------------


def feed(evo, fitness, err=0.5, steps=1):
    for _ in range(steps):
        evo._update(torch.arange(evo.D), fitness.clone(), torch.tensor(err))


def test_patience_restarts_when_a_slot_recovers():
    evo = EvoTerm(4, 100, fitness_ema=0.0, patience=3)
    low = torch.tensor([1.0, 0.0, 1.0, 1.0])
    feed(evo, low, steps=2)
    assert evo.condemned() == []
    feed(evo, torch.ones(4))
    feed(evo, low, steps=2)
    assert evo.condemned() == []
    feed(evo, low)
    assert evo.condemned() == [1]


def test_cap_takes_the_least_fit_first():
    evo = EvoTerm(5, 100, patience=1, max_resets=2)
    feed(evo, torch.tensor([0.03, 1.0, 0.01, 0.02, 1.0]))
    assert evo.condemned() == [2, 3, 0]
    assert [v[0] for v in evo._verdicts(None, None, evo.condemned())] == [2, 3]


def test_incompetent_judge_condemns_nobody():
    evo = EvoTerm(4, 100, patience=1, min_skill=0.2)
    feed(evo, torch.zeros(4), err=0.95, steps=5)           # R^2 = 0.10
    assert evo.condemned() == []


def test_never_measured_slot_is_not_unfit():
    evo = EvoTerm(4, 100, patience=1)
    evo._update(torch.tensor([0]), torch.tensor([0.0]), torch.tensor(0.5))
    assert evo.condemned() == [0]


def test_state_is_buffers_and_term_has_no_loss_or_parameters():
    evo = EvoTerm(4, 100, n_slots=4)
    assert list(evo.parameters()) == []
    assert {"fitness", "threshold", "judge_err", "unfit_steps", "cooldown_left", "resets"} <= set(dict(evo.named_buffers()))
    emb = torch.randn(8, 4, 4, requires_grad=True)
    out = evo(None, forward_record(emb, torch.randn(8, 4, 2), IDMHead(4, 2)))
    assert out["loss"] == 0 and not any(v.requires_grad for v in out.values())


def test_validation_does_not_steer_selection():
    evo = EvoTerm(4, 100).eval()
    before = copy.deepcopy(evo.state_dict()), evo.gen.get_state()
    evo(None, forward_record(torch.randn(8, 4, 4), torch.randn(8, 4, 2), IDMHead(4, 2)))
    for k, v in evo.state_dict().items():
        torch.testing.assert_close(v, before[0][k], rtol=0, atol=0, equal_nan=True)
    assert torch.equal(evo.gen.get_state(), before[1])


# --- reset ------------------------------------------------------------------------------


@pytest.mark.parametrize("hidden", [192, 96])              # 192: no input layer (LeWM default); 96: input_proj
def test_reset_changes_exactly_the_slots_entries(hidden, smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path, f"model.predictor.hidden_dim={hidden}", "evo.interval=1",
                 "evo.patience=1", "evo.stop_frac=1.0")
    batch = tr.to_device(next(iter(tr.data.train)))
    for _ in range(2):
        tr.train_step(batch)                               # fill AdamW's averages
    evo, head = evo_of(tr), next(t for t in tr.terms if t.name == "idm").head
    assert isinstance(tr.model.predictor.transformer.input_proj, nn.Linear) == (hidden != 192)
    evo.unfit_steps.zero_()
    evo.unfit_steps[5] = 10                                # exactly one condemned slot
    evo.fitness[5] = 0.0

    named = {id(p): n for n, p in [*tr.model.named_parameters(), *tr.terms.named_parameters()]}
    before = {id(p): p.detach().clone() for p in tr.params}
    state = {id(p): {k: v.clone() for k, v in tr.opt.state[p].items()} for p in tr.params}
    groups = slot_entries(tr.model, head, 5, evo.D)
    events = evo.edit_weights(ctx_of(tr, batch))
    assert [e["slot"] for e in events] == [5]

    touched = {}
    for p, idx in [e for g in groups.values() for e in g]:
        touched.setdefault(id(p), torch.zeros_like(p, dtype=torch.bool))[idx] = True
    assert len(touched) == (7 if hidden == 192 else 6)     # 2 write + 2 guess + judge + 2 (or 1) predictor readers
    for p in tr.params:
        mask = touched.get(id(p), torch.zeros_like(p, dtype=torch.bool))
        assert torch.equal(p[~mask], before[id(p)][~mask]), named[id(p)]
        for k in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(tr.opt.state[p][k][~mask], state[id(p)][k][~mask]), named[id(p)]
            assert (tr.opt.state[p][k][mask] == 0).all(), named[id(p)]
        assert torch.equal(tr.opt.state[p]["step"], state[id(p)]["step"])
    for p, idx in groups["read"] + groups["guess"]:
        assert (p[idx] == 0).all()
    W, row = groups["write"][0]
    assert not torch.equal(W[row], before[id(W)][row])


def test_reborn_slot_has_typical_spread_and_is_neutral(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path, *TRIGGER, "evo.max_resets=1")
    batch = tr.to_device(next(iter(tr.data.train)))
    evo, head = evo_of(tr), next(t for t in tr.terms if t.name == "idm").head
    evo.unfit_steps[5], evo.fitness[5] = 10, 0.0
    assert len(evo.edit_weights(ctx_of(tr, batch))) == 1
    tr.model.eval()
    with torch.no_grad():
        z = tr.model.encode(dict(batch))["emb"].flatten(0, 1)
        others = torch.arange(evo.D) != 5
        assert abs(z[:, 5].mean()) < 1e-3
        torch.testing.assert_close(z[:, 5].std(), z[:, others].std(0).median(), rtol=0.05, atol=0)
        nudged = z.clone()
        nudged[:, 5] += 3.0
        assert torch.equal(head(z, z), head(nudged, nudged))   # the judge ignores the newborn


def test_reborn_slot_can_learn_again(smoke_cfg, fake, tmp_path):
    """Zeroed readers must still get gradients, or a reset slot stays dead forever."""
    tr = trainer(smoke_cfg, fake, tmp_path, "evo.patience=1", "evo.interval=1", "evo.stop_frac=1.0",
                 "optimizer.lr=1e-3", "trainer.epochs=2", "trainer.max_steps=null")
    batch = tr.to_device(next(iter(tr.data.train)))
    for _ in range(4):                                         # step 1 has lr 0, and LeWM's block gates start at 0
        tr.train_step(batch)
    evo, head = evo_of(tr), next(t for t in tr.terms if t.name == "idm").head
    evo.unfit_steps[5], evo.fitness[5] = 10, 0.0
    evo.edit_weights(ctx_of(tr, batch))
    evo.interval = 10**9                                       # no more resets
    assert (head.net[0].weight[:, 5] == 0).all()
    tr.train_step(batch)
    for group in slot_entries(tr.model, head, 5, evo.D).values():
        for p, idx in group:
            assert p[idx].abs().sum() > 0


def test_ema_target_copy_follows_the_reset(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path, "anti_collapse=ema_target", "evo.interval=1", "evo.patience=1",
                 "evo.stop_frac=1.0")
    evo = evo_of(tr)
    evo.unfit_steps[5], evo.fitness[5] = 10, 0.0
    evo.edit_weights(ctx_of(tr, tr.to_device(next(iter(tr.data.train)))))
    torch.testing.assert_close(tr.ema.projector.net[-1].weight[5], tr.model.projector.net[-1].weight[5])


def test_cap_cooldown_and_stop_in_a_real_run(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path, "trainer.epochs=2", "trainer.max_steps=null", *TRIGGER,
                 "evo.n_slots=null", "evo.max_resets=3", "evo.cooldown=1000", "evo.stop_frac=0.5")
    tr.fit()                                                  # 12 steps, resets allowed up to step 6
    rows = list(csv.DictReader(open(tmp_path / "evo_events.csv")))
    per_step = {}
    for r in rows:
        per_step.setdefault(int(r["step"]), []).append(int(r["slot"]))
    assert set(per_step) == {1, 2, 3, 4, 5, 6} and all(len(v) == 3 for v in per_step.values())
    slots = [s for v in per_step.values() for s in v]
    assert len(set(slots)) == len(slots)                      # cooldown: nobody is reset twice
    assert evo_of(tr).resets.sum() == len(slots)


# --- dream veto -----------------------------------------------------------------------------


def plant(tr, used: int, unused: int):
    """Two slots the judge ignores completely. The dream uses `used` (its way out of the
    predictor is amplified) and ignores `unused` (its way out is cut). LeWM's blocks start
    with closed gates, so pred_proj's first layer is the dream's only reader here."""
    head = next(t for t in tr.terms if t.name == "idm").head
    with torch.no_grad():
        W = tr.model.pred_proj.net[0].weight
        W[:, used] *= 10
        W[:, unused] = 0
        for i in (used, unused):
            head.net[0].weight[:, [i, 192 + i]] = 0
    evo = evo_of(tr)
    for i in (used, unused):
        evo.unfit_steps[i], evo.fitness[i] = 10, 0.0
    return evo


@pytest.mark.parametrize("veto", [False, True])
def test_future_relevant_but_action_irrelevant_slot(veto, smoke_cfg, fake, tmp_path):
    """The resting-cube case: without the veto both planted slots are erased; with it,
    only the one nobody uses."""
    tr = trainer(smoke_cfg, fake, tmp_path, f"evo.dream_veto={veto}", "evo.interval=1", "evo.patience=1",
                 "evo.stop_frac=1.0")
    evo = plant(tr, used=5, unused=9)
    batch = tr.to_device(next(iter(tr.data.train)))
    before = tr.model.projector.net[-1].weight.detach().clone()
    events = {e["slot"]: e for e in evo.edit_weights(ctx_of(tr, batch))}
    assert {i: e["action"] for i, e in events.items()} == {5: "spared" if veto else "reset", 9: "reset"}
    W = tr.model.projector.net[-1].weight
    assert torch.equal(W[5], before[5]) == veto and not torch.equal(W[9], before[9])
    assert evo.spared.sum() == int(veto) and evo.resets.sum() == 2 - int(veto)
    if veto:
        assert events[5]["dream_use"] > 2 * events[5]["dream_bar"] > 2 * events[9]["dream_use"]
        assert evo.unfit_steps[5] == 0 and evo.cooldown_left[5] == 0  # re-examined after a new patience window


def test_spared_slots_do_not_use_up_the_reset_cap(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path, "evo.dream_veto=true", "evo.interval=1", "evo.patience=1",
                 "evo.stop_frac=1.0", "evo.max_resets=2")
    evo, batch = evo_of(tr), tr.to_device(next(iter(tr.data.train)))
    for i in range(20):
        evo.unfit_steps[i], evo.fitness[i] = 10, i * 1e-6         # condemned in slot order
    evo.dream_use = lambda ctx, z, slots: (torch.where(slots < 10, 1.0, 0.0), 0.5)  # 0-9 are used
    events = evo.edit_weights(ctx_of(tr, batch))
    assert [e["slot"] for e in events if e["action"] == "reset"] == [10, 11]
    assert [e["slot"] for e in events if e["action"] == "spared"] == list(range(10))
    assert (evo.unfit_steps[12:20] == 10).all()                   # not reached: they keep their place


def test_dream_use_matches_really_nudging_the_dream(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path)
    evo = plant(tr, used=5, unused=9)
    ctx, m = ctx_of(tr, tr.to_device(next(iter(tr.data.train)))), tr.model.eval()
    with torch.no_grad():
        z = m.encode(dict(ctx.batch))["emb"]
        r, bar = evo.dream_use(ctx, z.flatten(0, 1), torch.tensor([5, 20]))
        a, h = m.action_encoder(ctx.batch["action"])[:, :3], 0.05
        base = m.predict(z[:, :3], a)[:, -1]
        for k, i in enumerate((5, 20)):
            d = torch.zeros_like(z[:, :3])
            d[:, -1, i] = h * z[:, 2, i].std(unbiased=False)
            fd = (m.predict(z[:, :3] + d, a) - m.predict(z[:, :3] - d, a))[:, -1].norm(dim=1).mean() / (2 * h)
            torch.testing.assert_close(r[k], fd / spread(base), rtol=0.02, atol=1e-5)
        err = ((base - z[:, 3]).norm(dim=1).mean() / spread(base)).clamp(max=1)
    assert bar == pytest.approx(0.5 * err.item() / 192**0.5, rel=1e-3)


def test_veto_run_name_and_floor_warning(smoke_cfg):
    veto = (*IDM_EVO, "evo.dream_veto=true")
    assert smoke_cfg(*veto).run_name == "smoke-sigreg-idm-evoveto-s0"
    with pytest.warns(UserWarning, match="block all resets"):
        build_evo(smoke_cfg(*veto, "sur.enabled=true"), 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_evo(smoke_cfg(*veto), 10)
        build_evo(smoke_cfg(*veto, "sur.enabled=true", "sur.m=0"), 10)


# --- wiring ---------------------------------------------------------------------------------


def test_off_by_default_and_needs_the_idm_judge(smoke_cfg):
    assert build_evo(smoke_cfg(), 10) == []
    assert "evo" not in smoke_cfg("aux_loss=idm").run_name
    with pytest.raises(ValueError, match="aux_loss=idm"):
        build_evo(smoke_cfg("evo.enabled=true"), 10)
    assert smoke_cfg(*IDM_EVO).run_name == "smoke-sigreg-idm-evo-s0"
    assert smoke_cfg(*IDM_EVO, "sur.enabled=true").run_name == "smoke-sigreg-idm-sur-evo-s0"


def test_measuring_without_resets_does_not_change_training(smoke_cfg, fake, tmp_path):
    """Fitness is only a measurement: same weights as plain IDM until a reset fires."""
    plain = Trainer(smoke_cfg("aux_loss=idm"), data=fake(), run_dir=tmp_path / "a")
    plain.fit()                                                # finish before building the next: building reseeds
    evo = trainer(smoke_cfg, fake, tmp_path / "b")
    evo.fit()
    assert evo_of(evo).fitness.isfinite().any()
    for p, q in zip(plain.model.parameters(), evo.model.parameters()):
        assert torch.equal(p, q)


def test_full_arm_runs_and_logs(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path, "sur.enabled=true", "sur.m=0.5", "sur.g_max=1.19", "sur.check_every=0",
                 *TRIGGER)
    tr.fit()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert {"evo/fit_mean", "evo/threshold", "evo/judge_skill", "evo/n_resets", "sur/floor", "idm/enc_loss"} <= set(rows[0])
    assert float(rows[-1]["evo/n_resets"]) > 0


# --- detached judge (evo.detach_judge): selection instead of IDM's gradient -------------------

DJ = ("evo.enabled=true", "evo.detach_judge=true")             # plain SIGReg, aux_loss=none


def test_detached_judge_wiring_and_run_names(smoke_cfg):
    assert smoke_cfg(*DJ).run_name == "smoke-sigreg-none-evodj-s0"
    assert smoke_cfg(*DJ, "evo.dream_veto=true").run_name == "smoke-sigreg-none-evodjveto-s0"
    assert smoke_cfg(*IDM_EVO).run_name == "smoke-sigreg-idm-evo-s0"           # old names unchanged
    assert smoke_cfg(*IDM_EVO, "evo.dream_veto=true").run_name == "smoke-sigreg-idm-evoveto-s0"
    with pytest.raises(ValueError, match="action_dim"):
        build_evo(smoke_cfg(*DJ), 10)                                           # needs the action size
    (evo,) = build_evo(smoke_cfg(*DJ), 10, action_dim=10)
    assert evo.isolated_params() and set(map(id, evo.isolated_params())) == set(map(id, evo.parameters()))
    assert EvoTerm(4, 100).isolated_params() == []


def test_encoder_gets_zero_gradient_from_the_detached_judge(smoke_cfg, fake, tmp_path):
    from jepa_research.train import jepa_forward
    tr = Trainer(smoke_cfg(*DJ), data=fake(), run_dir=tmp_path)
    batch = tr.to_device(next(iter(tr.data.train)))
    fwd, _ = jepa_forward(tr.model, batch, tr.cfg, tr.ema)
    fwd.terms = {t.name: t for t in tr.terms}
    out = evo_of(tr)(tr.model, fwd)
    assert out["loss"] > 0 and out["judge_loss"] == out["loss"].detach()
    out["loss"].backward()
    for n, p in tr.model.named_parameters():
        assert p.grad is None or not p.grad.any(), n
    assert all(p.grad is not None and p.grad.any() for p in evo_of(tr).judge.parameters())


def test_detached_judge_does_not_change_training_until_a_reset(smoke_cfg, fake, tmp_path):
    """Measuring only: same model weights as plain SIGReg, even with a huge judge gradient
    (the judge is clipped as its own group, so it can't shrink the model's step)."""
    plain = Trainer(smoke_cfg("trainer.grad_clip=1e-3"), data=fake(), run_dir=tmp_path / "a")
    plain.fit()                                                # finish before building the next: building reseeds
    dj = Trainer(smoke_cfg(*DJ, "evo.max_resets=0", "trainer.grad_clip=1e-3"), data=fake(), run_dir=tmp_path / "b")
    dj.fit()
    assert evo_of(dj).fitness.isfinite().any()
    for p, q in zip(plain.model.parameters(), dj.model.parameters()):
        assert torch.equal(p, q)


def test_detached_judge_resets_fire_on_plain_sigreg(smoke_cfg, fake, tmp_path):
    tr = Trainer(smoke_cfg(*DJ, *TRIGGER), data=fake(), run_dir=tmp_path)
    judge = evo_of(tr).judge
    tr.fit()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert {"evo/judge_loss", "evo/fit_mean", "evo/n_resets"} <= set(rows[0]) and "idm/enc_loss" not in rows[0]
    assert float(rows[-1]["evo/n_resets"]) > 0 and float(rows[-1]["evo/loss"]) > 0
    import sys
    from jepa_research.lewm import REPO_ROOT
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from evo_report import report
    assert "Evo:" in report(tmp_path) and "resets of" in report(tmp_path)   # report reads evo/judge_loss
    events = list(csv.DictReader(open(tmp_path / "evo_events.csv")))
    for e in events[-2:]:                                  # the judge stops reading a reborn slot
        i = int(e["slot"])
        if int(e["step"]) == tr.step:
            W = judge.net[0].weight
            assert (W[:, i] == 0).all() and (W[:, 192 + i] == 0).all()


# --- competitive evo: unique fitness, rank selection, residual rebirth ------------------------

from jepa_research.regularizers.evo import residual_direction, unique_fitness  # noqa: E402

COMP = ("evo.fitness=unique", "evo.select=rank", "evo.rebirth=residual")
# rank rounds every step from step 1: judge gate off, grace 1, no stop
RANK_NOW = ("evo.min_skill=-1e9", "evo.patience=1", "evo.period=1", "evo.stop_frac=1.0")


def moments(x, y):
    xc, yc = x - x.mean(0), y - y.mean(0)
    return xc.T @ xc / len(x), xc.T @ yc / len(x), yc.pow(2).sum(1).mean()


def refit_loss(Sxx, Sxy, Syy, cols, lam):
    """Penalized loss of the ridge readout that uses only `cols` (the independent, slow way)."""
    S, c = Sxx[cols][:, cols], Sxy[cols]
    return Syy - torch.trace(c.T @ torch.linalg.solve(S + lam * torch.eye(len(cols), dtype=S.dtype), c))


def test_unique_fitness_equals_refitting_without_the_slot():
    g = torch.Generator().manual_seed(0)
    D, A = 4, 2
    x = torch.randn(500, 2 * D, generator=g, dtype=torch.float64) @ torch.randn(2 * D, 2 * D, generator=g, dtype=torch.float64)
    y = x[:, :3] @ torch.randn(3, A, generator=g, dtype=torch.float64) + torch.randn(500, A, generator=g, dtype=torch.float64)
    Sxx, Sxy, Syy = moments(x, y)
    ridge = 1e-3
    lam = ridge * Sxx.diagonal().mean()
    f = unique_fitness(Sxx, Sxy, Syy, D, ridge)
    full = refit_loss(Sxx, Sxy, Syy, list(range(2 * D)), lam)
    for i in range(D):
        keep = [c for c in range(2 * D) if c not in (i, D + i)]
        torch.testing.assert_close(f[i], (refit_loss(Sxx, Sxy, Syy, keep, lam) - full) / Syy, rtol=1e-6, atol=1e-9)


def duplicated_slots(N=4000, seed=0):
    """Slots 0 and 1 are exact copies carrying action 0; slot 2 alone carries action 1; 3-5 are noise.
    Each action is a slot's CHANGE between the two notes, as in real IDM."""
    g = torch.Generator().manual_seed(seed)
    zt = torch.randn(N, 6, generator=g)
    d = torch.randn(N, 2, generator=g)
    zn = zt + 0.3 * torch.randn(N, 6, generator=g)
    zn[:, 0] = zt[:, 0] + d[:, 0]
    zt[:, 1], zn[:, 1] = zt[:, 0], zn[:, 0]                 # slot 1 = slot 0, in both notes
    zn[:, 2] = zt[:, 2] + d[:, 1]
    a = d + 0.05 * torch.randn(N, 2, generator=g)
    return zt, zn, a


def test_copies_of_a_useful_slot_each_score_about_zero():
    zt, zn, a = duplicated_slots()
    Sxx, Sxy, Syy = moments(torch.cat([zt, zn], 1).double(), a.double())
    f = unique_fitness(Sxx, Sxy, Syy, 6, 1e-3)
    assert f[0] < 0.01 and f[1] < 0.01                      # each copy is covered by the other
    assert f[2] > 0.4                                       # the only carrier of action 1: ~half the variance
    assert f[3:].max() < 0.01
    # the fixed-judge alternative (remove the slot, don't refit) calls the copies useful:
    x = torch.cat([zt, zn], 1).double()
    W = torch.linalg.pinv(x - x.mean(0)) @ (a.double() - a.double().mean(0))   # min-norm: both copies used
    base = ((x - x.mean(0)) @ W - (a - a.mean(0)).double()).pow(2).sum(1).mean()
    xa = x.clone()
    xa[:, [0, 6]] = x[:, [0, 6]].mean(0)                    # slot 0 removed, judge NOT refit
    abl = ((xa - x.mean(0)) @ W - (a - a.mean(0)).double()).pow(2).sum(1).mean()
    assert (abl - base) / Syy > 0.1


def test_running_moments_give_the_same_unique_fitness():
    zt, zn, a = duplicated_slots()
    evo = EvoTerm(6, 100, fitness="unique", action_dim=2, unique_ema=0.5)
    for k in range(0, 4000, 1000):                          # four batches; EMA + bias correction
        evo._accumulate(torch.cat([zt[k:k + 1000], zn[k:k + 1000]], 1), a[k:k + 1000])
    f = evo.unique_from_moments()
    assert f[0] < 0.01 and f[1] < 0.01 and f[2] > 0.4


def test_rank_selection_takes_the_least_fit_after_grace_and_skips_cooldown():
    evo = EvoTerm(6, 1000, select="rank", rank_k=2, period=10, patience=3, min_skill=0.2)
    assert (evo.interval, evo.max_resets) == (10, 2)
    f = torch.tensor([0.5, 0.1, 0.4, 0.05, 0.3, 0.2])
    for step in range(3):
        assert evo.condemned() == []                        # grace: gate open < 3 steps
        evo.fitness_ema = 0.0
        evo._update(torch.arange(6), f, torch.tensor(0.5))  # skill 0.75 >= 0.2
    assert evo.condemned() == [3, 1, 5, 4, 2, 0]            # every slot, least fit first, no absolute bar
    evo.cooldown_left[3] = 5
    assert evo.condemned()[:2] == [1, 5]
    evo._update(torch.arange(6), f, torch.tensor(0.95))      # skill 0.1 < gate
    assert evo.condemned() == []


def test_residual_direction_finds_the_missing_feature():
    g = torch.Generator().manual_seed(0)
    N, hidden = 3000, 20
    dH = torch.randn(N, hidden, generator=g)                # change of the projector's input between frames
    W = torch.linalg.qr(torch.randn(hidden, 5, generator=g))[0].T   # 5 existing slots (rows)
    missing = torch.randn(hidden, generator=g)
    missing -= W.T @ (W @ missing)                          # a feature no slot carries
    missing /= missing.norm()
    a = torch.stack([dH @ W[0], dH @ missing], 1) + 0.05 * torch.randn(N, 2, generator=g)
    dz = dH @ W.T                                           # what the slots see
    judge = torch.linalg.lstsq(dz, a).solution              # the best judge on the existing slots
    r = a - dz @ judge
    u = residual_direction(dH, r)[:, 0]
    assert abs(u @ missing) > 0.95
    new_slot = dH @ u
    assert abs(torch.corrcoef(torch.stack([new_slot, dH @ missing]))[0, 1]) > 0.95


@pytest.mark.parametrize("judge", ["idm", "dj"])
def test_competitive_evo_runs_logs_and_names(judge, smoke_cfg, fake, tmp_path):
    base = IDM_EVO if judge == "idm" else DJ
    cfg = smoke_cfg(*base, *COMP, *RANK_NOW, "evo.rank_k=2", "evo.cooldown=100")
    assert cfg.run_name == ("smoke-sigreg-idm-evocomp-s0" if judge == "idm" else "smoke-sigreg-none-evodjcomp-s0")
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path)
    tr.fit()
    events = list(csv.DictReader(open(tmp_path / "evo_events.csv")))
    assert {"rank", "n_candidates", "max_cos"} <= set(events[0])
    by_step = {}
    for e in events:
        by_step.setdefault(e["step"], []).append(e)
    for round_ in by_step.values():                         # every round: exactly rank_k, least fit first
        assert [int(e["rank"]) for e in round_] == [0, 1]
        assert all(0 <= float(e["max_cos"]) <= 1 for e in round_)
    assert len({e["slot"] for e in events}) == len(events)  # cooldown: nobody twice
    assert int(evo_of(tr).resets.sum()) == len(events)     # (train.csv logs the count before a step's resets)


def test_residual_rebirth_writes_the_top_direction_at_typical_spread(smoke_cfg, fake, tmp_path):
    tr = trainer(smoke_cfg, fake, tmp_path, "evo.rebirth=residual", "evo.select=rank", "evo.fitness=unique",
                 "evo.rank_k=1", "evo.period=1000")
    batch = tr.to_device(next(iter(tr.data.train)))
    tr.train_step(batch)
    evo = evo_of(tr)
    head = next(t for t in tr.terms if t.name == "idm").head
    u, H = evo._residual_directions(ctx_of(tr, batch), head)
    i = 7
    proj = tr.model.projector.net[-1]
    hidden = evo._projector_hidden(ctx_of(tr, batch))
    std = proj(hidden).std(dim=0).median()
    with torch.no_grad():
        evo._rebirth(ctx_of(tr, batch), head, i, H, std, direction=u[:, 0])
    w = proj.weight[i]
    assert abs(torch.nn.functional.cosine_similarity(w, u[:, 0].to(w), dim=0)) > 0.999
    z_i = H @ w + proj.bias[i]
    assert abs(z_i.mean()) < 1e-4 and abs(z_i.std() / std - 1) < 1e-3
    for p, idx in slot_entries(tr.model, head, i, evo.D)["read"]:
        assert (p[idx] == 0).all()


def test_defaults_keep_the_old_state_and_names(smoke_cfg):
    evo = EvoTerm(6, 100)
    assert set(evo.state_dict()) == {"fitness", "judge_err", "threshold", "unfit_steps", "cooldown_left", "resets", "spared"}
    assert not evo.competitive
    assert smoke_cfg(*IDM_EVO, "evo.fitness=unique").run_name == "smoke-sigreg-idm-evocomp-s0"
    assert smoke_cfg(*IDM_EVO, *COMP, "evo.dream_veto=true").run_name == "smoke-sigreg-idm-evocompveto-s0"


def test_running_moments_are_unbiased_from_the_first_batch():
    """One batch into a slow running average (0.99) must give exactly that batch's answer,
    also when the notes are far from zero-mean (bias correction + centering)."""
    zt, zn, a = duplicated_slots(N=1000)
    x = torch.cat([zt, zn], 1) + 5.0
    evo = EvoTerm(6, 100, fitness="unique", action_dim=2, unique_ema=0.99)
    evo._accumulate(x, a)
    Sxx, Sxy, Syy = moments(x.double(), a.double())
    torch.testing.assert_close(evo.unique_from_moments(), unique_fitness(Sxx, Sxy, Syy, 6, 1e-3).float(),
                               rtol=1e-3, atol=1e-4)


# --- span rebirth + oldest-first selection ---------------------------------------------------

from jepa_research.metrics import n_components, out_of_span_share  # noqa: E402
from jepa_research.regularizers.evo import span_direction  # noqa: E402

SPAN = ("evo.select=oldest", "evo.rebirth=span", "evo.min_skill=-1e9", "evo.patience=1", "evo.period=1",
        "evo.stop_frac=1.0", "evo.rank_k=2", "evo.cooldown=100", "evo.followup=2")


def test_span_direction_is_a_new_axis_still_aimed_at_the_residual():
    g = torch.Generator().manual_seed(0)
    N, hidden = 4000, 30
    H = torch.randn(N, hidden, generator=g)
    dH = torch.randn(N, hidden, generator=g)
    W = torch.linalg.qr(torch.randn(hidden, 5, generator=g))[0].T      # 5 existing slots
    inside, outside = W[0], torch.randn(hidden, generator=g)
    outside -= W.T @ (W @ outside)
    outside /= outside.norm()
    r = (dH @ (0.8 * inside + 0.6 * outside))[:, None] + 0.05 * torch.randn(N, 1, generator=g)
    Z = H @ W.T
    u_res = residual_direction(dH, r)[:, 0]
    u_span, k = span_direction(H, dH, r, Z, 0.99)
    u_span = u_span[:, 0]
    assert k == 5
    share = lambda u: out_of_span_share(torch.cat([Z, (H @ u)[:, None]], 1), 5)  # noqa: E731
    assert share(u_res) < 0.5                                  # the plain residual direction re-blends
    assert share(u_span) > 0.99                                # span: a new axis
    assert abs(u_span @ outside) > 0.95                        # ... carrying the residual's out-of-span part
    H2 = torch.randn(N, hidden, generator=g)                   # ... and still new on frames it never saw
    assert out_of_span_share(torch.cat([H2 @ W.T, (H2 @ u_span)[:, None]], 1), 5) > 0.95


def test_span_direction_says_when_there_is_no_room():
    g = torch.Generator().manual_seed(0)
    H, dH, r = torch.randn(20, 64, generator=g), torch.randn(20, 64, generator=g), torch.randn(20, 2, generator=g)
    _, k = span_direction(H, dH, r, torch.randn(20, 40, generator=g), 0.99)   # 40 slots, 20 frames
    assert k == -1


def test_pcs_and_out_of_span_share_on_known_cases():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(1000, 3, generator=g)
    z = torch.cat([base, base @ torch.randn(3, 5, generator=g), torch.randn(1000, 1, generator=g)], 1)
    assert n_components(z, 0.99) == 4
    assert out_of_span_share(z, 3) < 1e-6                     # a blend of the first three
    assert out_of_span_share(z, 8) > 0.99                     # the independent one


def test_oldest_selection_is_round_robin_after_grace():
    evo = EvoTerm(6, 1000, select="oldest", rank_k=2, period=10, patience=2)
    assert (evo.interval, evo.max_resets) == (10, 2)
    evo._update(torch.arange(6), torch.ones(6), torch.tensor(0.5))
    assert evo.condemned() == []                               # grace
    evo._update(torch.arange(6), torch.ones(6), torch.tensor(0.5))
    first = evo.condemned()
    assert sorted(first) == list(range(6))                     # everybody, in a fixed random order
    evo.born_step[first[:2]] = 10                              # the first two were just reborn
    assert evo.condemned()[-2:] == first[:2]                   # ... so they go to the back
    evo.cooldown_left[first[2]] = 3
    assert first[2] not in evo.condemned()


@pytest.mark.parametrize("judge", ["idm", "dj"])
def test_span_rebirth_runs_logs_and_follows_up(judge, smoke_cfg, fake, tmp_path):
    base = IDM_EVO if judge == "idm" else DJ
    # more frames per batch than slots, and a wider projector input, so there is room for a new axis
    cfg = smoke_cfg(*base, *SPAN, "model.projector.hidden_dim=512", "trainer.max_steps=6", "trainer.log_every=1")
    assert cfg.run_name == ("smoke-sigreg-idm-evospan-s0" if judge == "idm" else "smoke-sigreg-none-evodjspan-s0")
    tr = Trainer(cfg, data=fake(n_train=480, batch_size=80), run_dir=tmp_path)
    tr.fit()
    events = list(csv.DictReader(open(tmp_path / "evo_events.csv")))
    resets = [e for e in events if e["action"] == "reset"]
    follow = [e for e in events if e["action"] == "followup"]
    assert len(resets) == 2 * 6 and int(evo_of(tr).resets.sum()) == len(resets)
    for e in resets:
        assert int(float(e["span_k"])) > 0                    # there was room: the span path ran
        assert 0 <= float(e["out_share"]) <= 1                # held-out frames: not 1 by construction
        for c in ("rank_before", "rank_after", "pcs99_before", "pcs99_after"):
            assert float(e[c]) > 0
    # every slot reborn at step s <= 4 is followed up at s + 2
    assert {(e["slot"], int(e["step"])) for e in follow} == {(e["slot"], int(e["step"]) + 2) for e in resets
                                                             if int(e["step"]) + 2 <= 6}
    assert all(0 <= float(e["out_share"]) <= 1 for e in follow)
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert all(1 <= float(r["z_pcs99_batch"]) <= cfg.embed_dim for r in rows)
    import sys
    from jepa_research.lewm import REPO_ROOT
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from evo_report import report
    text = report(tmp_path)
    assert "out-of-span share at birth" in text and "span follow-up" in text


def test_span_state_only_when_on():
    assert "followup_due" not in EvoTerm(6, 100).state_dict()
    assert {"followup_due", "born_step", "gate_open"} <= set(EvoTerm(6, 100, select="oldest", rebirth="span").state_dict())


def test_oldest_never_repeats_a_slot_before_the_round_robin_comes_around(smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg(*IDM_EVO, *SPAN, "evo.cooldown=0", "trainer.max_steps=4")   # no cooldown to hide behind
    tr = Trainer(cfg, data=fake(), run_dir=tmp_path)
    tr.fit()
    slots = [e["slot"] for e in csv.DictReader(open(tmp_path / "evo_events.csv")) if e["action"] == "reset"]
    assert len(slots) == 8 and len(set(slots)) == 8
