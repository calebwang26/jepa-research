"""Every switch combination trains a few steps without errors and writes its logs."""

from __future__ import annotations

import csv
import math

import pytest
import torch

from conftest import SMOKE, tworoom_available
from jepa_research.train import Trainer, load_config, main

COMBOS = [(a, x) for a in ("none", "ema_target", "vicreg", "sigreg") for x in ("none", "idm")]


@pytest.mark.parametrize("anti,aux", COMBOS)
def test_every_switch_combination_runs(smoke_cfg, fake, tmp_path, anti, aux):
    cfg = smoke_cfg(f"anti_collapse={anti}", f"aux_loss={aux}")
    summary = Trainer(cfg, data=fake(), run_dir=tmp_path).fit()
    assert summary["steps"] == 3
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert len(rows) == 3
    assert all(math.isfinite(float(r["loss"])) for r in rows)
    cols = set(rows[0])
    assert ("sigreg/raw" in cols) == (anti == "sigreg")
    assert ("vicreg/var" in cols) == (anti == "vicreg")
    assert ("ema_momentum" in cols) == (anti == "ema_target")
    assert ("idm/enc_loss" in cols) == (aux == "idm")
    val = list(csv.DictReader(open(tmp_path / "val.csv")))
    assert {"z_eff_rank", "cls_eff_rank", "z_dead_slots"} <= set(val[0])
    assert (tmp_path / "checkpoints" / "weights_epoch_1.pt").exists()


def test_idm_head_is_trained(smoke_cfg, fake, tmp_path):
    tr = Trainer(smoke_cfg("aux_loss=idm"), data=fake(), run_dir=tmp_path)
    head = next(t for t in tr.terms if t.name == "idm").head.net[0].weight
    before = head.detach().clone()
    tr.fit()
    assert not torch.equal(before, head.detach())


def test_same_seed_same_run_different_seed_different_run(smoke_cfg, fake, tmp_path):
    def final_loss(seed, sub):
        tr = Trainer(smoke_cfg(f"seed={seed}"), data=fake(seed=seed), run_dir=tmp_path / sub)
        tr.fit()
        return next(tr.model.parameters()).detach().clone()

    a, b, c = final_loss(0, "a"), final_loss(0, "b"), final_loss(1, "c")
    torch.testing.assert_close(a, b)
    assert not torch.equal(a, c)


def test_bad_switch_value_is_rejected(smoke_cfg, fake, tmp_path):
    with pytest.raises(ValueError, match="anti_collapse"):
        Trainer(smoke_cfg("anti_collapse=sigrge"), data=fake(), run_dir=tmp_path)


def test_run_name_default():
    cfg = load_config([SMOKE, "anti_collapse=vicreg", "aux_loss=idm", "seed=2"])
    assert cfg.run_name == "smoke-vicreg-idm-s2"


@pytest.mark.skipif(not tworoom_available(), reason="needs ~/.stable-wm/tworoom.h5")
def test_real_data_end_to_end(tmp_path):
    """The command-line entry point on real recorded data (Two-Room)."""
    summary = main([SMOKE, f"output_dir={tmp_path}", "aux_loss=idm"])
    assert summary["steps"] == 3
    assert math.isfinite(summary["loss"])
