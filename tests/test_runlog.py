"""The CSV logger across code versions: a spot box relaunched on a newer main resumes a run
whose train.csv an older version started."""

from __future__ import annotations

import csv

import pytest

from jepa_research.runlog import RunLog


def test_resumed_file_keeps_its_columns_and_drops_new_ones(smoke_cfg, tmp_path):
    (tmp_path / "train.csv").write_text("step,loss\n1,0.5\n")
    log = RunLog(tmp_path, smoke_cfg())
    with pytest.warns(UserWarning, match="z_eff_rank_batch"):
        log.log("train", 2, {"loss": 0.4, "z_eff_rank_batch": 30.0})
    log.log("train", 3, {"loss": 0.3, "z_eff_rank_batch": 31.0})  # warned once, still no crash
    log.close()
    rows = list(csv.DictReader(open(tmp_path / "train.csv")))
    assert [r["step"] for r in rows] == ["1", "2", "3"] and set(rows[0]) == {"step", "loss"}


def test_a_file_this_run_started_still_refuses_late_columns(smoke_cfg, tmp_path):
    log = RunLog(tmp_path, smoke_cfg())
    log.log("train", 1, {"loss": 0.5})
    with pytest.raises(KeyError, match="new columns"):
        log.log("train", 2, {"loss": 0.4, "surprise": 1.0})
