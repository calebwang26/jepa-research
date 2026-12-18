"""scripts/evo_report.py on files with known answers, and on a real (tiny) evo run."""

import sys

import pandas as pd
import pytest

from jepa_research.lewm import REPO_ROOT
from jepa_research.train import Trainer

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from evo_report import drop_replayed, report  # noqa: E402
from slot_census import census  # noqa: E402


def test_replayed_rows_after_a_resume_are_dropped():
    # crash after step 40, resumed from 20; then crash after 50, resumed from 40. Two resets share step 30.
    steps = [10, 20, 30, 30, 40, 30, 30, 40, 50, 50]
    df = pd.DataFrame({"step": steps, "v": range(10)})
    assert drop_replayed(df)["v"].tolist() == [0, 1, 5, 6, 7, 8, 9]
    df = pd.DataFrame({"step": [10, 20, 30, 40, 20, 30, 10, 20], "v": range(8)})
    assert drop_replayed(df)["v"].tolist() == [6, 7]


def test_r2_and_gate(tmp_path):
    pd.DataFrame({"step": [50, 100, 150, 200], "idm/enc_loss": [1.0, 0.9, 0.7, 0.5]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"step": [200], "idm/enc_loss": [0.6]}).to_csv(tmp_path / "val.csv", index=False)
    text = report(tmp_path, bins=2)
    assert "Latest bin: R2 0.400, ABOVE evo's gate of 0.2" in text and "step 200: R2 0.400" in text
    assert "Evo:" not in text


def test_run_without_idm_is_refused(tmp_path):
    pd.DataFrame({"step": [50], "loss": [1.0]}).to_csv(tmp_path / "train.csv", index=False)
    with pytest.raises(SystemExit, match="no IDM judge"):
        report(tmp_path)


def test_run_with_no_data_yet_does_not_stop_the_report(tmp_path):
    assert "No data yet" in report(tmp_path)
    (tmp_path / "train.csv").touch()
    assert "No data yet" in report(tmp_path)
    with pytest.raises(SystemExit, match="no such run folder"):  # a typo is not a fresh run
        report(tmp_path / "typo")


def test_on_a_real_evo_run(smoke_cfg, fake, tmp_path):
    cfg = smoke_cfg("aux_loss=idm", "evo.enabled=true", "evo.min_skill=-1e9", "evo.noise_frac=1e6", "evo.patience=1",
                    "evo.interval=1", "evo.stop_frac=1.0")
    Trainer(cfg, data=fake(), run_dir=tmp_path).fit()
    assert "6 resets of 6 different slots, 0 spared" in report(tmp_path)

    ev = pd.read_csv(tmp_path / "evo_events.csv")
    pd.concat([ev, ev[ev["step"] == 3]]).to_csv(tmp_path / "evo_events.csv", index=False)  # step 3 replayed
    assert "6 resets of 6 different slots, 0 spared" in report(tmp_path)


def test_slot_census_in_measure_only_mode(smoke_cfg, fake, tmp_path):
    # every slot is unfit from the first step (huge bar, no gate), but max_resets=0 never resets
    cfg = smoke_cfg("aux_loss=idm", "evo.enabled=true", "evo.max_resets=0", "evo.min_skill=-1e9",
                    "evo.noise_frac=1e6", "evo.n_slots=null", "evo.patience=2", "evo.interval=1",
                    "evo.stop_frac=1.0", "checkpoint.every_steps=1")
    Trainer(cfg, data=fake(), run_dir=tmp_path).fit()
    assert not (tmp_path / "evo_events.csv").exists()
    text = census(tmp_path)
    assert "slots measured: 192 of 192" in text
    assert "below the bar at noise_frac 1000000.0: 192" in text
    assert "would be reset now (below the bar >= patience 2 steps): 192" in text
    assert "resets actually done: 0" in text
