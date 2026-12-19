"""I23: the practice rows never touch what the model is scored on, and a model that practised is refused there."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from jepa_research import practice
from jepa_research.cube_planning import episode_and_step, planning_starts, run_planning, valid_start_rows


@pytest.fixture
def h5(tmp_path, monkeypatch):
    from test_eval import make_cube_like_h5

    monkeypatch.setattr(practice, "PROTOCOL", (8, 12))
    return make_cube_like_h5(tmp_path / "c.h5", n_eps=60)


def test_rounds_are_disjoint_and_clear_of_everything_scored(h5):
    held = np.arange(0, 60, 7)
    protocol = set(planning_starts(h5, 8, 42, extra=12)[1].tolist())
    ep, step = episode_and_step(h5)
    valid = valid_start_rows(ep, step)
    seen, sizes = set(), [5, 3, 4, 5, 2]  # rounds of different sizes stay disjoint
    for k, n in enumerate(sizes, 1):
        rows, eps = practice.practice_rows(h5, k, n, held_out=held)
        assert len(rows) == n == len(set(eps.tolist())) and np.array_equal(ep[rows], eps) and np.isin(rows, valid).all()
        assert not set(eps.tolist()) & (protocol | set(held.tolist()) | seen)
        seen |= set(eps.tolist())
        assert np.array_equal(rows, practice.practice_rows(h5, k, n, held_out=held)[0])
    assert not np.array_equal(step[practice.practice_rows(h5, 1, 5)[0]], np.zeros(5))  # starts are not all the first frame


def test_practice_rows_refuses_what_it_cannot_give(h5):
    with pytest.raises(ValueError, match="episodes, 50 asked"):
        practice.practice_rows(h5, 1, 50)
    for k in (0, practice.MAX_ROUNDS + 1):
        with pytest.raises(ValueError, match="practice round"):
            practice.practice_rows(h5, k, 2)


def write_run(path, section):
    path.mkdir()
    OmegaConf.save(OmegaConf.create({"seed": 0, **section}), path / "config.yaml")
    return path


def test_a_model_is_not_scored_on_episodes_it_practised_on(tmp_path):
    run = write_run(tmp_path / "m1", {"sleep": {"practice": {"records": ["r.npz"], "share": 0.5, "episodes": [3, 9, 4]}}})
    assert practice.practised_episodes(run).tolist() == [3, 4, 9]
    practice.refuse_practised(run, [1, 2], "planning")
    with pytest.raises(ValueError, match="m1 practised on 2 of the episodes planning uses"):
        practice.refuse_practised(run, [9, 3, 1], "planning")
    for name, s in (("plain", {}), ("nap", {"sleep": {"mode": "nap"}}),
                    ("share0", {"sleep": {"practice": {"records": ["r.npz"], "share": 0.0}}})):
        assert not len(practice.practised_episodes(write_run(tmp_path / name, s)))
    assert not len(practice.practised_episodes(tmp_path / "no_such_run"))
    with pytest.raises(ValueError, match="does not say on which episodes"):
        practice.practised_episodes(write_run(tmp_path / "mute", {"sleep": {"practice": {"records": ["r.npz"], "share": 0.5}}}))


def test_start_at_is_the_whole_list():
    for kw in ({"start_at": [1, 2, 3]}, {"start_at": [1, 1]}, {"start_at": [1, 2], "extra_eval": 4},
               {"start_at": [1, 2], "start_episodes": [0]}):
        with pytest.raises(ValueError, match="start_at is the whole list"):
            run_planning("random", 2, **kw)
