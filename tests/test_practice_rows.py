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


def test_random_plan_is_one_of_cems_own_first_round_candidates():
    """The coverage control must differ from M1's practice in the choosing only: same candidates, no choice."""
    import gymnasium as gym
    import stable_worldmodel as swm
    import torch

    from jepa_research.cube_planning import EpisodeSeeding, RandomPlan

    seen = []

    class Model(torch.nn.Module):
        def get_cost(self, info, candidates):
            seen.append(candidates.clone())
            return candidates.pow(2).sum((2, 3))

    def solver(random):
        s = swm.solver.CEMSolver(model=Model(), num_samples=8, n_steps=2, topk=3, device="cpu", seed=0)
        s.configure(action_space=gym.spaces.Box(-1, 1, (3, 5), np.float32), n_envs=3,
                    config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5, warm_start=True))
        return EpisodeSeeding(42).wrap(RandomPlan().wrap(s) if random else s)

    def info(eps):
        e = torch.tensor(eps)[:, None]
        return {"goal_ep_idx": e, "goal_step_idx": e * 10 + 25, "step_idx": torch.zeros_like(e)}

    cem = solver(False).solve(info([4, 5, 6]))
    first_rounds = [seen[0][0], seen[2][0], seen[4][0]]  # two rounds per episode
    seen.clear()
    out = solver(True).solve(info([4, 5, 6]))
    assert not seen  # the model is never asked
    assert out["actions"].shape == cem["actions"].shape == (3, 5, 25) and out["actions"].dtype == cem["actions"].dtype
    for plan, round1 in zip(out["actions"], first_rounds):
        hit = [k for k in range(8) if torch.equal(plan, round1[k])]
        assert len(hit) == 1 and hit[0] > 0  # one of the sampled ones, not the do-nothing mean
    again = solver(True).solve(info([9, 5]))["actions"][1]
    assert torch.equal(again, out["actions"][1])  # an episode's plan does not depend on its batch


def test_random_plans_are_for_recording_only():
    from jepa_research.cube_planning import run_planning

    with pytest.raises(ValueError, match="record=True"):
        run_planning("x.pt", random_plans=True)
