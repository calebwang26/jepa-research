"""Cube planning check, shared by scripts/cube_plan_check.py (Phase 1, published models)
and scripts/eval_run.py (our checkpoints). Same code, so the numbers are comparable.

LeWM's own evaluation protocol (third_party/le-wm/eval.py + config/eval/cube.yaml):
start from a recorded expert state, goal = the state 25 steps later, 50-step budget,
CEM planner, success = cube within 4 cm of its goal. Run on more episodes, saving
facts about each one so we can ask *which* episodes fail.

Subsets (thresholds from results/phase1/README.md):
  must_move    the cube's goal is more than 4 cm away. Otherwise the episode counts as
               solved at the start (success only checks the cube's position), so the
               headline number includes free wins.
  turn_needed  must_move AND the cube must turn more than 5 degrees (cube yaw folded
               to its 90-degree symmetry). Phase 1: these succeed 14-19% vs 51%.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .evaluation import fold
from .fovea import PlanningFovea
from .lewm import LEWM_DIR
from .reality_fitness import LABEL_FACTS, PlanRecorder

MOVE_CM = 4.0
TURN_DEG = 5.0
POSE_DEG = (10, 15, 30)  # rotation-aware success: within 4 cm AND folded yaw error <= this


def planner_cache_dir(h5_path) -> str:
    """stable-worldmodel's planner reads <cache_dir>/datasets/<name>.h5. Return a cache_dir
    for an h5 that lives anywhere (a symlink next to it if needed)."""
    h5 = Path(h5_path).expanduser().resolve()
    if h5.parent.name == "datasets":
        return str(h5.parent.parent)
    root = h5.parent / "_swm_cache"
    link = root / "datasets" / h5.name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(h5)
    return str(root)


def episode_facts(start_obs, start_yaw, goal_yaw, start_pos, goal_pos) -> dict:
    n = len(start_obs)
    obs = np.asarray(start_obs).reshape(n, -1)
    eff_yaw = np.arctan2(obs[:, 16], obs[:, 15])
    s_yaw, g_yaw = np.asarray(start_yaw).reshape(-1), np.asarray(goal_yaw).reshape(-1)
    s_pos, g_pos = np.asarray(start_pos).reshape(n, 3), np.asarray(goal_pos).reshape(n, 3)
    return {
        "rel_yaw_deg": np.degrees(fold(eff_yaw - s_yaw, np.pi / 2)),
        "goal_yaw_change_deg": np.degrees(fold(g_yaw - s_yaw, np.pi / 2)),
        "move_cm": 100 * np.linalg.norm(g_pos - s_pos, axis=1),
        "lifted_at_start": s_pos[:, 2] > 0.03,
        "contact_at_start": obs[:, 18] > 0.5,
    }


def subset_masks(move_cm, goal_yaw_change_deg) -> dict:
    move = np.asarray(move_cm) > MOVE_CM
    return {"all": np.ones(len(move), bool), "must_move": move,
            "turn_needed": move & (np.asarray(goal_yaw_change_deg) > TURN_DEG)}


def summarize(success, facts) -> dict:
    """Headline: success = cube within 4 cm (LeWM/OGBench's rule, position only).
    With final_yaw_err_deg in facts, also a rotation-aware view: success_pose<d> = success
    AND the cube's final yaw is within d degrees of the goal's (folded to the cube's
    90-degree symmetry, so 0-45). On turn_needed: the final yaw error next to the error at
    the start (what doing nothing would leave), and the fraction that at least halved it."""
    out = {}
    success = np.asarray(success, bool)
    yaw_end = facts.get("final_yaw_err_deg")
    have_pose = yaw_end is not None and np.isfinite(np.asarray(yaw_end, float)).all()
    for name, mask in subset_masks(facts["move_cm"], facts["goal_yaw_change_deg"]).items():
        out[f"plan/{name}/success"] = float(success[mask].mean()) if mask.any() else float("nan")
        out[f"plan/{name}/n"] = int(mask.sum())
        if not have_pose or not mask.any():
            continue
        end = np.asarray(yaw_end, float)[mask]
        start = np.asarray(facts["goal_yaw_change_deg"], float)[mask]
        for d in POSE_DEG:
            out[f"plan/{name}/success_pose{d}"] = float((success[mask] & (end <= d)).mean())
        if name == "turn_needed":
            out[f"plan/{name}/yaw_err_end_mean"] = float(end.mean())
            out[f"plan/{name}/yaw_err_end_median"] = float(np.median(end))
            out[f"plan/{name}/yaw_err_start_mean"] = float(start.mean())
            out[f"plan/{name}/yaw_err_start_median"] = float(np.median(start))
            out[f"plan/{name}/yaw_err_halved"] = float((end < 0.5 * start).mean())
    if have_pose and "final_dist_cm" in facts:
        # Sanity check: the planner stops an episode at success, so the final position
        # should agree with the success flag (1.0 = every episode agrees).
        out["plan/check/final_pos_matches_success"] = float(
            ((np.asarray(facts["final_dist_cm"]) <= 100 * 0.04) == success).mean())
    return out


def final_cube_pose(world, n: int, log=print):
    """Cube position (n,3) and yaw (n,) in each of the first n envs after world.evaluate.
    Episodes run in 'wait' mode: an env that reached the goal is not stepped again, so this
    is the pose at success (or at the end of the budget for a failure). NaN if unreadable,
    so the position-only headline never depends on it."""
    try:
        from ogbench.manipspace import lie

        pos, yaw = [], []
        for env in world.envs.envs[:n]:
            q = np.asarray(env.unwrapped._data.joint("object_joint_0").qpos, float).copy()
            pos.append(q[:3])
            yaw.append(float(lie.SO3(wxyz=q[3:7]).compute_yaw_radians()))
        return np.array(pos), np.array(yaw)
    except Exception as e:  # noqa: BLE001
        log(f"  could not read the final cube pose ({e!r}); rotation-aware success skipped")
        return np.full((n, 3), np.nan), np.full(n, np.nan)


# I13 phase 2: planning with the run's distractor painted in. The goal image gets a square of its own,
# drawn under an episode key no recorded episode uses, so its place and colour are independent of the
# observation's square (a planner that matched the square would be chasing a pixel, not the cube).
GOAL_KEY = 10_000_000


class PlanningPainter:
    """Paints the run's distractor onto the planner's inputs the way training painted it.

    The policy sees no episode index, so this is told each env's recorded episode and start step
    up front and counts its own calls: stable-worldmodel's World calls get_action once per env
    step, all envs in lockstep, so on call t env i shows the scene of episode ep[i] at step
    start[i] + t. The observation square comes from Distractor.state(ep[i], start[i] + t):
    fixed = constant for the episode, drift = moving by the same rule per step, flicker =
    redrawn per step, exactly as on the training frames. The goal (the recorded frame
    goal_offset steps later) gets Distractor.state(GOAL_KEY + ep[i], start[i] + goal_offset).
    A history axis (n, h, H, W, C) is painted frame by frame, frame j at step
    start + max(0, t - (h - 1 - j)) (the first frames of a fresh history repeat the start)."""

    def __init__(self, distractor, episodes, starts, goal_offset: int):
        self.d = distractor
        self.ep = np.asarray(episodes, dtype=np.int64).reshape(-1)
        self.start = np.asarray(starts, dtype=np.int64).reshape(-1)
        self.goal_offset = int(goal_offset)
        self.t = 0
        g = [self.d.state(GOAL_KEY + int(e), [int(s) + self.goal_offset]) for e, s in zip(self.ep, self.start)]
        self.goal_xy = np.concatenate([x for x, _ in g])
        self.goal_rgb = np.concatenate([c for _, c in g])

    def _paint(self, img, xy_rgb_for):
        a = np.asarray(img)
        out = a.copy()
        n = len(self.ep)
        if a.ndim == 5:  # (n, h, H, W, C)
            for i in range(n):
                xy, rgb = xy_rgb_for(i, a.shape[1])
                out[i] = self.d.draw(a[i], xy, rgb)
        else:  # (n, H, W, C)
            for i in range(n):
                xy, rgb = xy_rgb_for(i, 1)
                out[i] = self.d.draw(a[i][None], xy, rgb)[0]
        return out

    def obs_state(self, i: int, h: int):
        steps = self.start[i] + np.maximum(0, self.t - (h - 1 - np.arange(h)))
        return self.d.state(int(self.ep[i]), steps)

    def __call__(self, info: dict) -> dict:
        """A copy of the World's info dict with the squares painted; advances the step counter."""
        out = dict(info)
        if "pixels" in info:
            out["pixels"] = self._paint(info["pixels"], self.obs_state)
        if "goal" in info:
            out["goal"] = self._paint(info["goal"], lambda i, h: (np.repeat(self.goal_xy[i:i + 1], h, 0),
                                                                    np.repeat(self.goal_rgb[i:i + 1], h, 0)))
        self.t += 1
        return out


GOAL_OFFSET = 25  # third_party/le-wm/config/eval/cube.yaml eval.goal_offset_steps


def valid_start_rows(rows_ep, step_idx, goal_offset: int = GOAL_OFFSET) -> np.ndarray:
    """Every row that leaves goal_offset steps before its episode ends (eval.py's condition)."""
    rows_ep, step_idx = np.asarray(rows_ep).reshape(-1), np.asarray(step_idx).reshape(-1)
    ep_ids, inv = np.unique(rows_ep, return_inverse=True)
    ep_len = np.full(len(ep_ids), -1, dtype=np.int64)
    np.maximum.at(ep_len, inv, step_idx.astype(np.int64))  # = eval.get_episodes_length: max step + 1
    max_start = ep_len + 1 - goal_offset - 1
    return np.nonzero(step_idx <= max_start[inv])[0]


def start_rows(rows_ep, step_idx, num_eval: int, seed: int, goal_offset: int = GOAL_OFFSET, extra: int = 0) -> np.ndarray:
    """The recording rows the planner starts from: LeWM's eval.py sampling (a start must leave
    goal_offset steps before its episode ends), as a pure function of the episode and step columns
    so other code can know the planning episodes without the simulator (I14 snap-back keeps them
    out of its fit). extra: that many more rows after the usual num_eval, which do not change: drawn
    by a separate generator from the same range minus the first rows (run_planning's extra_eval)."""
    valid = valid_start_rows(rows_ep, step_idx, goal_offset)
    g = np.random.default_rng(seed)
    idx = np.sort(valid[g.choice(len(valid) - 1, size=num_eval, replace=False)])
    if extra:
        pool = np.setdiff1d(valid[: len(valid) - 1], idx)  # the same range the first draw used, minus its rows
        g2 = np.random.default_rng([int(seed), 1])
        idx = np.concatenate([idx, np.sort(g2.choice(pool, size=int(extra), replace=False))])
    return idx


def episode_and_step(h5_path) -> tuple[np.ndarray, np.ndarray]:
    """(episode, step in it) of every row of the recording."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(Path(h5_path).expanduser(), "r") as f:
        lens, offs = f["ep_len"][:], f["ep_offset"][:]
        ep_col = next((c for c in ("episode_idx", "ep_idx") if c in f), None)
        if ep_col is not None and "step_idx" in f:
            rows_ep, step = f[ep_col][:].reshape(-1), f["step_idx"][:].reshape(-1)
            if not np.array_equal(rows_ep[offs], np.arange(len(offs))):
                raise ValueError(f"{h5_path}: {ep_col} does not number episodes in ep_offset order")
        else:  # a recording without the columns (tests): derive them
            rows_ep = np.repeat(np.arange(len(lens)), lens)
            step = np.concatenate([np.arange(n) for n in lens])
    return np.asarray(rows_ep), np.asarray(step)


def planning_starts(h5_path, num_eval: int = 200, seed: int = 42, goal_offset: int = GOAL_OFFSET,
                    extra: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(rows, episode of each row) of the planner's start states, in run_planning's order, read from
    the recording: positions 0..num_eval-1 are the usual list, num_eval.. the extra ones."""
    rows_ep, step = episode_and_step(h5_path)
    idx = start_rows(rows_ep, step, num_eval, seed, goal_offset, extra)
    return idx, rows_ep[idx]


def planning_episodes(h5_path, num_eval: int = 200, seed: int = 42, goal_offset: int = GOAL_OFFSET,
                      extra: int = 0) -> np.ndarray:
    """Episode ids (rows of ep_len/ep_offset) of the planner's start states, read from the recording."""
    return np.unique(planning_starts(h5_path, num_eval, seed, goal_offset, extra)[1])


def sim_fact(info: dict, column: str, step: int, start_facts: dict):
    """A simulator fact (named by its dataset column) after `step` env steps: (n, d), or None if the env's info
    lacks it. At step 0 it is the dataset row's value (start_facts: {column: (n, ...)}): the world's info dict
    still describes the random reset then, because the dataset writes privileged_block_0_pos and the environment
    privileged/block_0_pos, so World.evaluate does not overwrite it with the state the episode starts from."""
    if step == 0:
        v = np.asarray(start_facts[column], dtype=float)
        return v.reshape(len(v), -1)
    for k in (column, column.replace("_", "/", 1)):
        if k in info:
            v = np.asarray(info[k], dtype=float)
            v = v[:, -1] if v.ndim == 3 else v  # (n, hist, d) -> (n, d)
            return v.reshape(len(v), -1)
    return None


class ReachTracker:
    """Records, per env and per env step, how close the gripper gets to the cube and whether it
    touches it, from the World's info dict (proprio_effector_pos, privileged_block_0_pos,
    proprio_gripper_contact: the same columns the dataset was recorded with) and, for step 0, from the
    dataset rows the episodes start at (start_facts, see sim_fact). Diagnostic only: the policy never
    sees it. Answers "did the planner reach the cube at all?"."""

    COLUMNS = ("proprio_effector_pos", "privileged_block_0_pos", "proprio_gripper_contact")

    def __init__(self, n: int, start_facts: dict):
        self.start_facts = {c: start_facts[c] for c in self.COLUMNS}
        self.min_cm = np.full(n, np.inf)
        self.first_contact = np.full(n, -1)  # first env step with contact; 0 = touching at the start
        self.t = 0

    def __call__(self, info: dict) -> None:
        ee, cube, contact = (sim_fact(info, c, self.t, self.start_facts) for c in self.COLUMNS)
        if ee is not None and cube is not None:
            self.min_cm = np.minimum(self.min_cm, 100 * np.linalg.norm(ee - cube, axis=1))
        if contact is not None:
            c = contact[:, 0] > 0.5
            self.first_contact[(self.first_contact < 0) & c] = self.t
        self.t += 1


def cost_weights(dim: int, spec: str) -> np.ndarray:
    """Per-dim goal-cost weights from a spec: 'mask:LO:HI' (dims [LO, HI) weigh 0), 'only:LO:HI' (only those
    dims count), 'scale:LO:HI:K' (those dims weigh K, the rest 1)."""
    parts = spec.split(":")
    kind = parts[0]
    if kind not in ("mask", "only", "scale") or len(parts) != (4 if kind == "scale" else 3):
        raise ValueError(f"cost weights {spec!r}: expected mask:LO:HI, only:LO:HI or scale:LO:HI:K")
    lo, hi = int(parts[1]), int(parts[2])
    if not 0 <= lo < hi <= dim:
        raise ValueError(f"cost weights {spec!r}: range outside a {dim}-number note")
    w = np.ones(dim, np.float32)
    if kind == "mask":
        w[lo:hi] = 0
    elif kind == "only":
        w[:] = 0
        w[lo:hi] = 1
    else:
        k = float(parts[3])
        if k < 0:
            raise ValueError(f"cost weights {spec!r}: negative weight")
        w[lo:hi] = k
    return w


def weighted_criterion(model, weights, basis=None) -> None:
    """Replace THIS model instance's goal cost (LeWM's JEPA.criterion: summed squared difference between the
    last predicted note and the goal note) with a per-dim weighted sum. Planner-side only.
    basis (D, D): weigh directions instead of raw dims; its columns are the directions (I22, pca)."""
    import types

    import torch.nn.functional as F

    w = torch.as_tensor(np.asarray(weights, np.float32))
    if w.ndim != 1 or (w < 0).any():
        raise ValueError("cost_dim_weights must be a 1-d array of non-negative weights")
    U = None if basis is None else torch.as_tensor(np.asarray(basis, np.float32))
    if U is not None and U.shape != (len(w), len(w)):
        raise ValueError(f"cost_basis must be ({len(w)}, {len(w)}), got {tuple(U.shape)}")

    def criterion(self, info_dict: dict):
        pred_emb, goal_emb = info_dict["predicted_emb"], info_dict["goal_emb"]
        if pred_emb.shape[-1] != len(w):
            raise ValueError(f"cost_dim_weights has {len(w)} dims, the notes {pred_emb.shape[-1]}")
        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)
        if U is not None:
            d = (pred_emb[..., -1:, :] - goal_emb[..., -1:, :].detach()) @ U.to(pred_emb.device, pred_emb.dtype)
            return (d.pow(2) * w.to(d.device, d.dtype)).sum(dim=tuple(range(2, pred_emb.ndim)))
        d2 = F.mse_loss(pred_emb[..., -1:, :], goal_emb[..., -1:, :].detach(), reduction="none")
        return (d2 * w.to(d2.device, d2.dtype)).sum(dim=tuple(range(2, pred_emb.ndim)))

    model.criterion = types.MethodType(criterion, model)
    model.cost_dim_weights, model.cost_basis = w, U


def read_rows(dataset, idx) -> dict:
    """dataset.get_row_data for any rows, in any order, repeats allowed: reads each distinct row once in
    increasing order (h5 fancy indexing needs strictly increasing indices) and returns them in idx's order."""
    idx = np.asarray(idx)
    uniq, inv = np.unique(idx, return_inverse=True)
    if len(uniq) == len(idx) and (uniq == idx).all():
        return dataset.get_row_data(idx)
    data = dataset.get_row_data(uniq)
    return {k: (np.asarray(v)[inv] if np.ndim(v) and len(v) == len(uniq) else v) for k, v in data.items()}


def subset_result(res: dict, keep) -> dict:
    """The rows `keep` (bool mask over episodes) of a run_planning result, for summarize/summarize_audit."""
    keep = np.asarray(keep, bool)
    n = len(keep)
    return {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == n else v) for k, v in res.items()}


def episode_seed(base: int, episode: int, start_step: int, step: int) -> int:
    """A 63-bit seed from (base seed, which episode and start, which env step): the same for an
    episode whatever batch it lands in or which other episodes replan with it."""
    import hashlib

    h = hashlib.sha256(f"{int(base)}:{int(episode)}:{int(start_step)}:{int(step)}".encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


class EpisodeSeeding:
    """Makes CEM's random numbers depend only on the episode and the step, not on the batch.

    stable-worldmodel's CEMSolver draws every env's samples from one generator seeded once, envs one
    after another (batch_size 1), so an episode's samples depend on which episodes share its batch and
    which of them replan at the same step. Wrapping solve() to solve each env alone, after reseeding the
    generator from (cem_seed, goal_ep_idx, goal_step_idx, step_idx), removes that: with batch_size 1 the
    algorithm is unchanged, only where its random numbers come from."""

    KEYS = ("goal_ep_idx", "goal_step_idx", "step_idx")

    def __init__(self, cem_seed: int):
        self.cem_seed = int(cem_seed)

    def wrap(self, solver):
        import torch as T

        if getattr(solver, "batch_size", 1) != 1:
            raise ValueError("episode seeding assumes the solver scores one env at a time (batch_size 1)")
        orig = solver.solve

        def solve(info_dict, init_action=None):
            missing = [k for k in self.KEYS if k not in info_dict]
            if missing:
                raise KeyError(f"episode seeding needs {missing} in the planner's info dict")
            ids = [np.asarray(info_dict[k].cpu() if T.is_tensor(info_dict[k]) else info_dict[k]).reshape(
                len(info_dict[k]), -1)[:, -1] for k in self.KEYS]
            n = len(ids[0])
            outs = []
            for i in range(n):
                solver.torch_gen.manual_seed(episode_seed(self.cem_seed, ids[0][i], ids[1][i], ids[2][i]))
                sub = {k: (v[i:i + 1] if (T.is_tensor(v) or isinstance(v, np.ndarray) or isinstance(v, list)) else v)
                       for k, v in info_dict.items()}
                outs.append(orig(sub, None if init_action is None else init_action[i:i + 1]))
            out = {"costs": sum((o["costs"] for o in outs), []),
                   "actions": T.cat([o["actions"] for o in outs]),
                   "mean": [T.cat([o["mean"][0] for o in outs])], "var": [T.cat([o["var"][0] for o in outs])]}
            return out
        solver.solve = solve
        return solver


class RandomPlan:
    """I23's coverage control: instead of searching, commit a random candidate of CEM's first sampling round.
    The candidates are drawn exactly as CEMSolver.solve draws its first round (same generator, same numbers,
    same mean and spread); one of them is picked by the next number of that generator, never candidate 0, which
    CEM sets to the mean (all zero: do nothing). The model is not asked what it thinks of any of them.
    Wrap it inside EpisodeSeeding, as the solver it replaces."""

    def wrap(self, solver):
        import torch as T

        if solver.num_samples < 2:
            raise ValueError("a random candidate needs num_samples >= 2 (candidate 0 is the mean)")

        def solve(info_dict, init_action=None):
            n = len(next(iter(info_dict.values())))
            mean, var = (x.to(solver.device) for x in solver.init_action_distrib(n, init_action))
            plans = []
            for i in range(0, n, solver.batch_size):
                m, v = mean[i:i + solver.batch_size], var[i:i + solver.batch_size]
                c = T.randn(len(m), solver.num_samples, solver.horizon, solver.action_dim, generator=solver.torch_gen,
                            device=solver.device, dtype=solver.dtype) * v.unsqueeze(1) + m.unsqueeze(1)
                k = T.randint(1, solver.num_samples, (len(m),), generator=solver.torch_gen, device=solver.device)
                plans.append(c[T.arange(len(m), device=solver.device), k])
            return {"costs": [float("nan")] * n, "actions": T.cat(plans).detach().cpu(), "mean": [mean.detach().cpu()],
                    "var": [var.detach().cpu()]}
        solver.solve = solve
        return solver


def expert_action_plan(dataset, rows, process, horizon: int, block: int) -> np.ndarray:
    """The expert's recorded actions from each start row, as a planner plan: (n, horizon, block * action_dim)
    in the planner's normalised action space, time-major within a block (as the planner flattens)."""
    rows = np.asarray(rows)
    idx = (rows[:, None] + np.arange(horizon * block)).reshape(-1)
    a = np.asarray(read_rows(dataset, idx)["action"], np.float64)  # start rows < 25 apart overlap
    a = process["action"].transform(a).astype(np.float32)
    return a.reshape(len(rows), horizon, -1)


class OracleInit:
    """NOT A SCORE: ground truth. At each batch's first solve, CEM's initial mean is the expert's recorded
    plan, so the expert's plan is CEM's first scored candidate and the search starts around it. (CEM returns
    the mean of its elites, not the best candidate, so its final cost is not guaranteed to be at or below the
    expert's.) Read as roughly what better search alone could give the same model."""

    def __init__(self, plan: np.ndarray):
        self.plan, self.used = plan, False

    def wrap(self, solver):
        import torch as T

        orig = solver.solve

        def solve(info_dict, init_action=None):
            if not self.used and len(next(iter(info_dict.values()))) == len(self.plan):
                self.used = True
                init_action = T.from_numpy(self.plan)
            return orig(info_dict, init_action)
        solver.solve = solve
        return solver


class PlanAudit:
    """Is the planner exploiting model error? Diagnostic only: it never changes what the planner does.
    At each batch's first solve (t=0, every env replans) it scores three plans with the planner's own
    cost: CEM's plan, the EXPERT's recorded actions from the same start (whose real end state is the
    goal frame), and all-zero actions, and keeps the dreams of CEM's and the expert's plans.
    - gap_k<j>: after j blocks (j*action_block env steps) of CEM's first plan (executed whole, no
      replanning in between), the squared distance between the note CEM dreamed for that moment and the
      note of the frame the simulator really reached. NaN for an env that already succeeded (stopped).
      Large gaps = the plan worked only in the dream. real_goal_gap: the real frame at the end of the
      plan vs the goal frame's note (CEM's dream said this would be about cost_cem).
    - expert_err_k<j>: squared distance between the expert plan's dream after j model steps and the
      note of the recorded frame j*action_block steps later. expert_err_k1 is the model's one-step error
      on these episodes, the natural scale for the costs (all costs are squared note distances, LeWM's
      criterion).
    - End of the episode ("was the dream wrong, or is the cost blind?"):
      pred_end_cost = the model's predicted cost of the plan made at the second solve (step h*block, when
      every env still running replans; that plan then runs to the end of the episode). NaN for envs that
      had already succeeded. real_end_cost = the planner's criterion on the REAL final frame: squared
      distance between its note and the goal frame's note (an env that succeeded is frozen at its success
      frame). Failure with real_end_cost low = the note cannot tell the reached state from the goal;
      real high but predicted low = the plan did not do what the model said."""

    def __init__(self, model, dataset, rows, process, edits=(), horizon: int = 5, block: int = 5,
                 action_stats=None):
        self.model, self.dataset, self.rows = model, dataset, np.asarray(rows)
        self.stats = action_stats  # action_prior.ActionStats (fit without the planning episodes) or None
        self.process, self.edits = process, list(edits)
        self.h, self.block, self.n = int(horizon), int(block), len(self.rows)
        self.t, self.policy, self.scored = 0, None, False
        nan = lambda *s: np.full((self.n, *s), np.nan)
        self.cost = nan(3)  # cem, expert, zero
        self.ood = nan(3)  # mean Mahalanobis distance of the blocks of: cem, expert; cem's share beyond q99
        self.gap, self.expert_err, self.real_goal_gap = nan(self.h), nan(self.h), nan()
        self.real_exec = None
        self.cem_dream = self.expert_dream = None
        self.solves, self.replan_idx, self.goal_note = 0, None, None
        self.pred_end_cost, self.real_end_cost = nan(), nan()
        self.pred_end_plain, self.real_end_plain = nan(), nan()  # the same two in LeWM's unweighted cost

    def expert_actions(self) -> np.ndarray:
        """(n, horizon, block * action_dim) in the planner's normalised action space."""
        return expert_action_plan(self.dataset, self.rows, self.process, self.h, self.block)

    def wrap_solver(self, solver):
        orig = solver.solve

        def solve(info_dict, init_action=None):
            out = orig(info_dict, init_action)
            self.solves += 1
            m = len(next(iter(info_dict.values())))
            if not self.scored:
                self.scored = True
                if m == self.n:
                    self._score(solver, info_dict, out)
            elif self.solves == 2 and self.replan_idx is not None and m == len(self.replan_idx):
                self._score_end(solver, info_dict, out)
            return out
        solver.solve = solve
        return solver

    @torch.no_grad()
    def _score(self, solver, info_dict, out):
        import torch as T
        dev, dt = solver.device, solver.dtype
        cem = out["actions"].to(dev, dt)
        expert = self.expert_actions()
        cand = T.stack([cem, T.from_numpy(expert).to(dev, dt), T.zeros_like(cem)], 1)
        if self.stats is not None:
            dc = self.stats.mahalanobis(out["actions"].float().cpu().numpy())  # (n, H)
            self.ood[:, 0], self.ood[:, 1] = dc.mean(1), self.stats.mahalanobis(expert).mean(1)
            self.ood[:, 2] = (dc > self.stats.q99).mean(1)
        cems, dreams = [], []
        for i in range(self.n):  # the solver scores one env at a time (batch_size 1); do the same
            infos = {}
            for k, v in info_dict.items():
                v = v[i:i + 1]
                if T.is_tensor(v):
                    v = v.to(dev, dt if v.is_floating_point() else None)
                    infos[k] = v.unsqueeze(1).expand(1, 3, *v.shape[1:])
                elif isinstance(v, np.ndarray):
                    infos[k] = np.repeat(v[:, None], 3, axis=1)
            self.cost[i] = self.model.get_cost(infos, cand[i:i + 1]).float().cpu().numpy()[0]
            pred = infos["predicted_emb"][0].float()  # (3, history + horizon, D)
            cems.append(pred[0, -self.h:].cpu())
            dreams.append(pred[1, -self.h:].cpu())
        self.cem_dream, self.expert_dream = T.stack(cems), T.stack(dreams)

    @torch.no_grad()
    def _score_end(self, solver, info_dict, out):
        """Predicted cost of the second plan (the one the episode ends on), per env that replanned."""
        import torch as T
        dev, dt = solver.device, solver.dtype
        plan = out["actions"].to(dev, dt)
        for i, env in enumerate(self.replan_idx):
            infos = {}
            for k, v in info_dict.items():
                v = v[i:i + 1]
                if T.is_tensor(v):
                    v = v.to(dev, dt if v.is_floating_point() else None)
                    infos[k] = v.unsqueeze(1)
                elif isinstance(v, np.ndarray):
                    infos[k] = v[:, None]
            self.pred_end_cost[env] = float(self.model.get_cost(infos, plan[i:i + 1, None]).float().cpu()[0, 0])
            if getattr(self.model, "cost_dim_weights", None) is not None:
                d = infos["predicted_emb"][0, 0, -1].float() - infos["goal_emb"].reshape(-1, infos["goal_emb"].shape[-1])[-1].float()
                self.pred_end_plain[env] = float(d.pow(2).sum())

    def finish_end(self, final_info: dict) -> None:
        """After world.evaluate: the planner's criterion on each env's real final frame (world.infos)."""
        if self.goal_note is None or self.policy is None:
            return
        # the final frame, plus where the hand is: the fovea edit (I07) aims its crop from these
        keep = ("pixels", "fovea_xy", "observation", "proprio/effector_pos", "proprio_effector_pos")
        real = self._encode({k: v for k, v in final_info.items() if k in keep})
        w = getattr(self.model, "cost_dim_weights", None)  # the planner's own (weighted) criterion
        U = getattr(self.model, "cost_basis", None)
        diff = real - self.goal_note
        self.real_end_plain = (diff ** 2).sum(-1).numpy()
        d2 = (diff if U is None else diff @ U.cpu()) ** 2
        self.real_end_cost = (d2 * (w.cpu() if w is not None else 1.0)).sum(-1).numpy()

    @torch.no_grad()
    def _encode(self, info: dict) -> "torch.Tensor":
        """Notes of the frames in a raw (n, history, ...) info dict, preprocessed as the planner does."""
        for e in self.edits:
            info = e(info)
        prep = self.policy._prepare_info({k: info[k] for k in ("pixels", "fovea_xy") if k in info})
        dev = next(self.model.parameters()).device
        enc = {k: v.to(dev).float() if torch.is_tensor(v) else torch.as_tensor(v, device=dev).float()
               for k, v in prep.items()}
        return self.model.encode(enc)["emb"][:, -1].float().cpu()

    def on_step(self, policy, info: dict) -> None:
        self.policy = policy
        j, r = divmod(self.t, self.block)
        if r == 0 and 1 <= j <= self.h and self.cem_dream is not None:
            # after j blocks of CEM's first plan; only envs still running (one that already succeeded
            # has stopped, so its frame is not the outcome of the plan)
            term = np.asarray(info.get("terminated", np.zeros(self.n)), bool).reshape(self.n, -1).any(1)
            real = self._encode(dict(info))
            gap = ((self.cem_dream[:, j - 1] - real) ** 2).sum(-1).numpy()
            self.gap[:, j - 1] = np.where(term, np.nan, gap)
            if j == self.h:
                self.real_exec, self.alive = real, ~term
        if self.t == self.h * self.block:  # every env still running replans now: the second solve, in order
            term = np.asarray(info.get("terminated", np.zeros(self.n)), bool).reshape(self.n, -1).any(1)
            self.replan_idx = np.nonzero(~term)[0]
        self.t += 1

    def finish(self) -> None:
        if self.expert_dream is None or self.policy is None:
            return
        for j in range(1, self.h + 1):
            d = read_rows(self.dataset, self.rows + j * self.block)
            info = {k: np.asarray(v)[:, None] for k, v in d.items()
                    if k == "pixels" or "effector" in k}
            enc = self._encode(info)
            self.expert_err[:, j - 1] = ((self.expert_dream[:, j - 1] - enc) ** 2).sum(-1).numpy()
            if j == self.h:
                self.goal_note = enc  # rows + h*block = the goal frame (run_planning checks goal_offset)
            if j == self.h and self.real_exec is not None:  # enc = the goal frame's note
                g = ((self.real_exec - enc) ** 2).sum(-1).numpy()
                self.real_goal_gap = np.where(self.alive, g, np.nan)

    def result(self) -> dict:
        r = {"cost_cem": self.cost[:, 0], "cost_expert": self.cost[:, 1], "cost_zero": self.cost[:, 2],
             "real_goal_gap": self.real_goal_gap,
             "pred_end_cost": self.pred_end_cost, "real_end_cost": self.real_end_cost,
             "ood_cem": self.ood[:, 0], "ood_expert": self.ood[:, 1], "ood_cem_q99frac": self.ood[:, 2]}
        if getattr(self.model, "cost_dim_weights", None) is not None:
            r.update(pred_end_plain=self.pred_end_plain, real_end_plain=self.real_end_plain)
        r.update({f"gap_k{j + 1}": self.gap[:, j] for j in range(self.h)})
        r.update({f"expert_err_k{j + 1}": self.expert_err[:, j] for j in range(self.h)})
        return r


PROPOSAL_AUDIT_COLS = ("cost_head_0", "cost_cem_0", "cost_head_1", "cost_cem_1")  # = proposal.AUDIT_COLS
AUDIT_COLS = ("cost_cem", "cost_expert", "cost_zero", "real_goal_gap", "pred_end_cost", "real_end_cost", "pred_end_plain", "real_end_plain", "ood_cem", "ood_expert", "ood_cem_q99frac", *(f"gap_k{j}" for j in range(1, 6)), *(f"expert_err_k{j}" for j in range(1, 6)))


def summarize_audit(res: dict) -> dict:
    """plan/audit/* from run_planning(..., audit=True). Medians (costs are heavy-tailed). 'onestep' = the
    expert plan's one-step dream error on the same episodes, the scale for the other numbers.
    gap_k<j>_over_onestep_<success|failure>: how far reality ended from CEM's dream after j blocks of its
    first plan, among episodes still running then (successes often finish within the first plan)."""
    if "cost_cem" not in res:
        return {}
    s = np.asarray(res["success"], bool)
    c, e, one = (np.asarray(res[k], float) for k in ("cost_cem", "cost_expert", "expert_err_k1"))
    ok = np.isfinite(c) & np.isfinite(e)

    def med(x, m):
        x = np.asarray(x, float)[m]
        return float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan")

    out = {"plan/audit/n": int(ok.sum()),
           "plan/audit/expert_rank": float((e[ok] < c[ok]).mean()) if ok.any() else float("nan"),
           "plan/audit/cost_cem_median": med(c, ok), "plan/audit/cost_expert_median": med(e, ok),
           "plan/audit/onestep_err_median": med(one, ok)}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["plan/audit/cost_expert_over_onestep"] = med(e / one, ok)
        if "expert_err_k5" in res:
            out["plan/audit/expert_err_k5_over_onestep"] = med(np.asarray(res["expert_err_k5"], float) / one, ok)
        if "real_goal_gap" in res:
            out["plan/audit/real_goal_gap_over_onestep"] = med(np.asarray(res["real_goal_gap"], float) / one, ok)
        if "ood_cem" in res and np.isfinite(np.asarray(res["ood_cem"], float)).any():
            # how far CEM's actions are from the recorded ones (Mahalanobis per 5-step block, ~5 typical)
            out["plan/audit/ood_expert_median"] = med(res["ood_expert"], ok)
            for name, m in (("success", ok & s), ("failure", ok & ~s)):
                out[f"plan/audit/ood_cem_{name}"] = med(res["ood_cem"], m)
                out[f"plan/audit/ood_cem_q99frac_{name}"] = float(np.nanmean(np.asarray(res["ood_cem_q99frac"], float)[m])) if m.any() else float("nan")
        for j in range(1, 6):
            if f"gap_k{j}" not in res:
                continue
            g = np.asarray(res[f"gap_k{j}"], float) / one
            for name, m in (("success", ok & s), ("failure", ok & ~s)):
                out[f"plan/audit/gap_k{j}_over_onestep_{name}"] = med(g, m)
                out[f"plan/audit/gap_k{j}_n_{name}"] = int((m & np.isfinite(g)).sum())
    # the split depends on where "close to the goal" is drawn, so it is given at three yardsticks
    masks = subset_masks(res["move_cm"], res["goal_yaw_change_deg"]) if "move_cm" in res else {}
    for q in (0.5, 0.75, 0.9):
        tag = f"q{int(round(q * 100))}"
        out.update(end_split(res, quantile=q, prefix=f"plan/audit/end_{tag}/"))
        for name in ("must_move", "turn_needed"):
            if name in masks:
                out.update(end_split(res, quantile=q, mask=masks[name], prefix=f"plan/audit/end_{tag}_{name}/"))
    return out

def sample_start_rows(step_idx, rows_ep, max_start: dict, num_eval: int, seed: int, extra_eval: int = 0,
                      start_episodes=None) -> np.ndarray:
    """Planning start rows. Default: eval.py's draw (rows whose step leaves room for the goal, num_eval of
    them, seeded), plus extra_eval more from a second generator. start_episodes: only rows of those episodes,
    from a separate generator ([seed, 2]), num_eval of them, sorted: the same rows for every arm that passes
    the same episodes and seed (held-out planning, e.g. the trainer's validation episodes)."""
    rows_ep = np.asarray(rows_ep).reshape(-1)
    step_idx = np.asarray(step_idx).reshape(-1)
    valid = np.nonzero(step_idx <= np.array([max_start[e] for e in rows_ep]))[0]
    if start_episodes is not None:
        eps = np.unique(np.asarray(start_episodes).reshape(-1))
        unknown = np.setdiff1d(eps, np.asarray(list(max_start)))
        if len(unknown):
            raise ValueError(f"{len(unknown)} start_episodes are not in the recording (e.g. {unknown[:5].tolist()})")
        pool = valid[np.isin(rows_ep[valid], eps)]
        if len(pool) < num_eval:
            raise ValueError(f"only {len(pool)} start rows in start_episodes, {num_eval} asked")
        g = np.random.default_rng([int(seed), 2])
        return np.sort(g.choice(pool, size=int(num_eval), replace=False))
    g = np.random.default_rng(seed)
    idx = np.sort(valid[g.choice(len(valid) - 1, size=num_eval, replace=False)])
    if extra_eval:
        pool = np.setdiff1d(valid[: len(valid) - 1], idx)  # the same range the first draw used, minus its rows
        g2 = np.random.default_rng([int(seed), 1])
        idx = np.concatenate([idx, np.sort(g2.choice(pool, size=int(extra_eval), replace=False))])
    return idx


def end_split(res: dict, quantile: float = 0.9, mask=None, prefix: str = "plan/audit/end/", yard_mask=None) -> dict:
    """"Was the dream wrong, or is the cost blind?" for the failed episodes. Yardstick: the `quantile`
    of the real final cost of the successes in `yard_mask` (default: must-move episodes when the facts are
    there, else all). Not all successes: an episode whose cube already sits within 4 cm of the goal succeeds
    at step 1 while the arm is far from the goal frame's pose, so its note is far from the goal note. A
    failure is
      aliasing        real_end_cost <= yardstick: the note says goal reached, the task says no
      dream_wrong     real > yardstick, predicted <= yardstick: the plan did not do what the model said
      both_far        real and predicted > yardstick: even the model did not expect to reach the goal
    Failures without a predicted cost (none expected: every failure replans) count as unscored."""
    if "real_end_cost" not in res:
        return {}
    s = np.asarray(res["success"], bool)
    keep = np.ones(len(s), bool) if mask is None else np.asarray(mask, bool)
    real, pred = np.asarray(res["real_end_cost"], float), np.asarray(res["pred_end_cost"], float)
    if yard_mask is None and "move_cm" in res and "goal_yaw_change_deg" in res:
        yard_mask = subset_masks(res["move_cm"], res["goal_yaw_change_deg"])["must_move"]
    ym = np.ones(len(s), bool) if yard_mask is None else np.asarray(yard_mask, bool)
    yard_src = real[s & ym & np.isfinite(real)]  # the same yardstick for every subset `mask`
    if len(yard_src) < 5:
        return {}
    yard = float(np.quantile(yard_src, quantile))
    f = ~s & keep & np.isfinite(real)
    out = {prefix + "yardstick": yard, prefix + "failures": int(f.sum()),
           prefix + "yardstick_n": int(len(yard_src)), prefix + "real_median_success": float(np.median(yard_src)),
           prefix + "pred_median_failure": float(np.nanmedian(pred[f])) if np.isfinite(pred[f]).any() else float("nan"),
           prefix + "real_median_failure": float(np.median(real[f])) if f.any() else float("nan")}
    lo_real, lo_pred = real <= yard, pred <= yard
    kinds = {"aliasing": f & lo_real, "dream_wrong": f & ~lo_real & np.isfinite(pred) & lo_pred,
             "both_far": f & ~lo_real & np.isfinite(pred) & ~lo_pred, "unscored": f & ~lo_real & ~np.isfinite(pred)}
    for k, m in kinds.items():
        out[prefix + k] = int(m.sum())
    return out


def run_planning(policy: str, num_eval: int = 200, seed: int = 42, batch: int = 25,
                 cache_dir: str | None = None, dataset_name: str = "cube_single_expert",
                 video_dir: Path | None = None, log=print, only=None, distractor=None, fovea=None,
                 budget: int | None = None, track: bool = False, audit: bool = False,
                 seeding: str = "episode", cem_seed: int | None = None, solver_overrides: dict | None = None,
                 oracle_init: bool = False, extra_eval: int = 0, cost_dim_weights=None,
                 precision=None, precision_mode: str = "weighted", precision_penalty: float = 0.0,
                 record: bool = False, cost_basis=None, model_hook=None, start_episodes=None, start_at=None, record_sink=None, proposal=None,
                 proposal_mode: str = "init", random_plans: bool = False) -> dict:
    """Plan `num_eval` episodes. policy: 'random', a HF repo id, or a path to a .pt
    with config.json next to it. Returns per-episode arrays (success + facts).
    only: positions in the sampled list to run (default all). With `only`, every
    batch is filmed into video_dir/batch<b>/env_<i>.mp4; otherwise just the first.
    distractor: a distractor.Distractor (the run's own) to paint on the planner's observation and
    goal images (PlanningPainter); None = clean frames.
    model_hook: a function applied to the loaded world model before planning (e.g. I14 snap-back,
    snapback.attach, which routes every imagined step through a clean-up); None = the model as loaded.
    fovea: a fovea.Fovea (the run's own, I07). Required for a model trained with a fovea: the planner
    then gets each frame's crop centre from the simulator's live hand position, and the goal's from
    the goal row's RECORDED hand position (PlanningFovea).
    budget: env steps allowed per episode (default LeWM's 50). track: record per episode the
    closest gripper-cube distance and the first contact step (ReachTracker; diagnostic).
    extra_eval: plan `extra_eval` more episodes AFTER the usual `num_eval`. The first `num_eval` are drawn
    exactly as without it (positions 0..num_eval-1 are the same start/goal pairs); the extra ones come from a
    separate generator, never repeat those rows, and take positions num_eval.. (sorted among themselves).
    With seeding='episode' every episode's outcome is independent of the others, so the first num_eval
    results equal a plain num_eval run's.
    cost_dim_weights: (D,) non-negative weights on the goal cost's squared note difference (weighted_criterion;
        None = LeWM's plain sum). The predictor still runs on the whole note; only the terminal distance
        changes. The audit (expert vs CEM, end of episode) then uses the same weighted cost.
    cost_basis: (D, D), with cost_dim_weights: the weights are for these directions (columns), not raw dims.
    record: I22, practice rows only: let every episode run its plans to the end (the environment's own
        terminate_at_goal=False) and return res["record"], the imagined and real notes and the actions of
        every committed plan, plus simulator facts as label_* arrays (reality_fitness.PlanRecorder). success is then "solved at some step within the budget", the
        same as ordinary planning's; the final pose is not (episodes go on after solving), so it is left out.
    record_sink: with record, a function called after every batch with that batch's record arrays (so a long
        recording can be kept as it goes).
    random_plans: NOT A SCORE, recording only. Every plan is a random first-round candidate instead of CEM's
        choice (RandomPlan): what the model's own choosing adds to its practice data.
    oracle_init: NOT A SCORE. CEM starts each episode from the expert's recorded plan (OracleInit): an
    upper bound for better search on the same model.
    solver_overrides: e.g. {"num_samples": 600, "topk": 60} or {"n_steps": 60}: CEM budget checks.
    seeding: 'batch' = LeWM's (CEM's random numbers depend on batch composition; replays at another
    batch size differ), 'episode' = reseed per episode and step (EpisodeSeeding; cem_seed overrides the
    base seed, for replay-noise estimates with the same episodes).
    audit: score CEM's vs the expert's plan and measure the dream-vs-reality gap of the executed plan
    (PlanAudit; diagnostic, adds per-episode cost_*/gap_k*/expert_err_k* columns).
    start_episodes: plan only from rows of these episodes (e.g. the trainer's validation episodes): num_eval
    rows from a separate seeded generator (sample_start_rows); every arm with the same episodes and seed gets
    the same rows.
    start_at: exactly these rows of the recording (num_eval of them), e.g. reality_fitness.practice_rows (I23).
    A model that practised in the simulator (I23) is refused if a planned row lies in an episode it practised on.
    proposal (I21): a proposal head (proposal.ProposalHead or a path to proposal_head.pt) that gives CEM its
    starting mean at EVERY solve from the current and goal notes (proposal.ProposalInit). proposal_mode:
    'init' = CEM starts at the head's plan; 'only' = execute the head's plan, no search (imitation control);
    'shuffled' = CEM starts at the plan for another env of the batch (control); 'shuffled_goal' = own
    current note, the partner env's goal note (control: does the plan use the goal?); 'zero' = execute an all-zero
    plan, no search (do-nothing control). Needs start_episodes, all held out from the head's training. With
    'init', adds per-episode cost_head_<j>/cost_cem_<j> (proposal.AUDIT_COLS): the model's cost of the head's
    plan and of CEM's returned plan at the episode's first (j=0) and second (j=1, the replan at step 25) solve."""
    if proposal is None and proposal_mode != "init":
        raise ValueError("proposal_mode only applies with a proposal head")
    if proposal is not None:
        from .proposal import MODES

        if proposal_mode not in MODES:
            raise ValueError(f"proposal_mode must be one of {MODES}, got {proposal_mode!r}")
        if oracle_init:
            raise ValueError("proposal and oracle_init both set CEM's starting mean; use one")
        if policy == "random":
            raise ValueError("a proposal head needs a world-model policy (it reads the model's notes)")
        if distractor is not None or fovea is not None:
            raise ValueError("proposal heads are trained on clean, full frames; distractor/fovea runs are not supported")
        if start_episodes is None:
            raise ValueError("a proposal head must be scored on held-out start rows: pass start_episodes")
        if cost_dim_weights is not None or precision is not None or model_hook is not None or record:
            raise ValueError("a proposal head has not been checked together with cost_dim_weights, precision, "
                             "model_hook or record: run them separately")
        n_plan = len(only) if only is not None else num_eval + extra_eval
        if proposal_mode in ("shuffled", "shuffled_goal") and (batch < 2 or n_plan % batch == 1 or n_plan < 2):
            raise ValueError(f"proposal_mode={proposal_mode!r} needs every batch to have at least 2 envs "
                             f"({n_plan} episodes in batches of {batch})")
    if start_episodes is not None and extra_eval:
        raise ValueError("extra_eval extends the default draw; with start_episodes ask for more num_eval instead")
    if start_at is not None:
        start_at = np.asarray(start_at, dtype=np.int64).reshape(-1)
        if start_episodes is not None or extra_eval or len(start_at) != num_eval or len(np.unique(start_at)) != num_eval:
            raise ValueError("start_at is the whole list: num_eval different rows, without start_episodes or extra_eval")
    if extra_eval and seeding != "episode":
        raise ValueError("extra_eval needs seeding='episode' (otherwise the first num_eval results change)")
    if seeding not in ("batch", "episode"):
        raise ValueError(f"seeding must be 'batch' (LeWM's: one generator per batch) or 'episode', got {seeding!r}")
    if cem_seed is not None and seeding != "episode":
        raise ValueError("cem_seed only applies with seeding='episode'")
    if audit and distractor is not None:
        raise ValueError("audit=True is for clean planning; the distractor run would encode painted frames")
    if cost_basis is not None and cost_dim_weights is None:
        raise ValueError("cost_basis needs cost_dim_weights")
    if record and (policy == "random" or audit or oracle_init or distractor is not None or seeding != "episode"):
        raise ValueError("record=True needs a model, seeding='episode', and no audit, distractor or oracle_init")
    if random_plans and (not record or proposal is not None):
        raise ValueError("random_plans is for recording practice (record=True), without a proposal head")
    os.environ.setdefault("MUJOCO_GL", "egl")
    import hdf5plugin  # noqa: F401
    import hydra
    import stable_worldmodel as swm
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from sklearn import preprocessing

    if str(LEWM_DIR) not in sys.path:
        sys.path.insert(0, str(LEWM_DIR))
    import eval as lewm_eval  # third_party/le-wm/eval.py (helpers only; its main is not run)

    cache_dir = cache_dir or str(Path.home() / ".stable-wm")
    with initialize_config_dir(config_dir=str(LEWM_DIR / "config" / "eval"), version_base=None):
        cfg = compose(config_name="cube", overrides=[
            f"eval.num_eval={num_eval}", f"seed={seed}", f"policy={policy}",
            f"eval.dataset_name={dataset_name}", f"+cache_dir={cache_dir}",
        ])
    if budget is not None:
        cfg.eval.eval_budget = int(budget)
    for k, v in (solver_overrides or {}).items():
        if k not in ("num_samples", "topk", "n_steps", "var_scale"):
            raise ValueError(f"solver override {k!r} not supported (num_samples, topk, n_steps, var_scale)")
        cfg.solver[k] = v
    if cfg.solver.topk > cfg.solver.num_samples:
        raise ValueError(f"CEM topk {cfg.solver.topk} > num_samples {cfg.solver.num_samples}")
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    if record:
        cfg.world.terminate_at_goal = False
    cfg.world.num_envs = batch
    transform = {"pixels": lewm_eval.img_transform(cfg), "goal": lewm_eval.img_transform(cfg)}
    dataset = lewm_eval.get_dataset(cfg, cfg.eval.dataset_name)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        col_data = dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        process[col] = preprocessing.StandardScaler().fit(col_data)
        if col != "action":
            process[f"goal_{col}"] = process[col]

    model = None
    if policy != "random":
        model = swm.wm.utils.load_pretrained(policy).to("cuda").eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        if cost_dim_weights is not None and precision is not None:
            raise ValueError("cost_dim_weights and precision both replace the goal cost: use one")
        if precision is not None:
            from .precision import Precision, install_precision

            prec = precision if isinstance(precision, Precision) else Precision.load(precision)
            install_precision(model, prec, precision_mode, precision_penalty)
            log(f"  planning cost: precision-weighted ({prec.mode}, {precision_mode}, penalty {precision_penalty})")
        if cost_dim_weights is not None:
            weighted_criterion(model, cost_dim_weights, cost_basis)
        if model_hook is not None:
            model = model_hook(model)
    head = None
    if proposal is not None:
        from .proposal import ProposalHead, check_fingerprint, check_proposal_fits, load_proposal

        head = proposal.to("cuda") if isinstance(proposal, ProposalHead) else load_proposal(proposal, "cuda")
        check_proposal_fits(head.meta, horizon=cfg.plan_config.horizon, block=cfg.plan_config.action_block,
                            goal_offset=cfg.eval.goal_offset_steps, action_mean=process["action"].mean_,
                            action_scale=process["action"].scale_, start_episodes=start_episodes)
        check_fingerprint(head.meta, model)
        log(f"  proposal head ({proposal_mode}): trained on {head.meta['train_pairs']} pairs from "
            f"{head.meta['train_episodes_n']} episodes of {head.meta['run_name']}")

    class PaintedPolicy(swm.policy.WorldModelPolicy):
        """WorldModelPolicy whose info dict goes through `edits` first, in order: the distractor
        (PlanningPainter) on every frame, then the fovea centres (PlanningFovea)."""

        def __init__(self, edits, tracker=None, audit=None, recorder=None, **kw):
            super().__init__(**kw)
            self.edits, self.tracker, self.audit, self.recorder = edits, tracker, audit, recorder

        def get_action(self, info_dict, **kw):
            if self.tracker is not None:
                self.tracker(info_dict)  # raw simulator state, before any edit
            if self.audit is not None:
                self.audit.on_step(self, info_dict)
            if self.recorder is not None:
                self.recorder.on_step(self, info_dict)
            for edit in self.edits:
                info_dict = edit(info_dict)
            action = super().get_action(info_dict, **kw)
            if self.recorder is not None:
                self.recorder.on_action(action)
            return action

    def make_policy(painter=None, tracker=None, audit=None, oracle=None, recorder=None, prop=None):
        # A fresh planner per batch: the policy keeps internal state (planned-action
        # queue, frame history), and reusing it across batches lowered success
        # (68% -> 54% on the same 50 episodes).
        if model is None:
            return swm.policy.RandomPolicy()
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        if random_plans:  # innermost: the seeding below then gives each episode its own random numbers, as for CEM
            RandomPlan().wrap(solver)
        if seeding == "episode":  # inside the audit wrapper, so the audit scores the seeded plan
            EpisodeSeeding(seed if cem_seed is None else cem_seed).wrap(solver)
        if oracle is not None:  # outside the seeding wrapper: it hands each env its slice of the plan
            oracle.wrap(solver)
        if prop is not None:  # likewise outside: a per-env (n, horizon, D) mean, sliced per env by the seeding
            prop.wrap(solver)
        if audit is not None:
            audit.wrap_solver(solver)
        if recorder is not None:
            recorder.wrap_solver(solver)
        kw = dict(solver=solver, config=swm.PlanConfig(**cfg.plan_config), process=process, transform=transform)
        edits = [e for e in (painter, PlanningFovea(fovea) if fovea is not None else None) if e is not None]
        if not edits and tracker is None and audit is None and recorder is None:
            return swm.policy.WorldModelPolicy(**kw)
        return PaintedPolicy(edits, tracker, audit, recorder, **kw)

    # Same start-state sampling as eval.py (or held-out start rows: start_episodes).
    ep_col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    if extra_eval and seeding != "episode":
        raise ValueError("extra_eval needs seeding='episode' (otherwise the first num_eval results change)")
    rows_ep = dataset.get_col_data(ep_col)
    if start_episodes is not None:  # held-out start rows (I21); extra_eval is refused with them above
        ep_ids = np.unique(rows_ep)
        ep_len = lewm_eval.get_episodes_length(dataset, ep_ids)
        max_start = dict(zip(ep_ids, ep_len - cfg.eval.goal_offset_steps - 1))
        idx = sample_start_rows(dataset.get_col_data("step_idx"), rows_ep, max_start, cfg.eval.num_eval,
                                cfg.seed, start_episodes=start_episodes)
    elif start_at is not None:
        idx = start_at
        if not np.isin(idx, valid_start_rows(rows_ep, dataset.get_col_data("step_idx"), cfg.eval.goal_offset_steps)).all():
            raise ValueError("start_at holds rows that leave no room for the goal, or are not in the recording")
    else:
        idx = start_rows(rows_ep, dataset.get_col_data("step_idx"), cfg.eval.num_eval, cfg.seed,
                         cfg.eval.goal_offset_steps, extra_eval)
    if str(policy).endswith(".pt"):
        from .practice import refuse_practised

        refuse_practised(Path(policy).expanduser().parent.parent, np.asarray(rows_ep).reshape(-1)[idx], "planning")
    start = read_rows(dataset, idx)
    goal = read_rows(dataset, idx + cfg.eval.goal_offset_steps)

    # Batches: each episode is a separate simulator process, and 200 at once exhausted
    # a 16 GB machine. Each batch gets a fresh World and policy.
    if video_dir is not None:
        Path(video_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    succ, end_pos, end_yaw, reach_cm, first_contact, audits, records, prop_audits = [], [], [], [], [], [], [], []
    action_stats = None
    pos = np.arange(len(idx)) if only is None else np.asarray(only, dtype=int)
    for b in range(0, len(pos), batch):
        sl = pos[b : b + batch]
        world = swm.World(**{**cfg.world, "num_envs": len(sl)}, image_shape=(224, 224))  # last batch may be smaller
        painter = None
        if distractor is not None and model is not None:
            painter = PlanningPainter(distractor, start[ep_col][sl], start["step_idx"][sl], cfg.eval.goal_offset_steps)

        def facts_at_start(columns):  # of the dataset rows these episodes start from (sim_fact's step 0)
            return {c: np.asarray(start[c])[sl] for c in columns}

        tracker = None
        if track and model is not None:
            tracker = ReachTracker(len(sl), facts_at_start(ReachTracker.COLUMNS))
        auditor = None
        if audit and model is not None and action_stats is None:
            from jepa_research.action_prior import fit_action_stats

            # recorded action blocks, normalised as the planner's; the 200 planning episodes are excluded
            action_stats = fit_action_stats(process["action"].transform(dataset.get_col_data("action")),
                                            dataset.get_col_data(ep_col), exclude=np.unique(start[ep_col]),
                                            block=cfg.plan_config.action_block)
            log(f"  audit: action statistics from {action_stats.n_blocks} blocks "
                f"({len(action_stats.fit_episodes)} episodes; q99 distance {action_stats.q99:.1f})")
        if audit and model is not None:
            auditor = PlanAudit(model, dataset, idx[sl], process,
                                edits=[PlanningFovea(fovea)] if fovea is not None else (),
                                horizon=cfg.plan_config.horizon, block=cfg.plan_config.action_block,
                                action_stats=action_stats)
        oracle = None
        if oracle_init and model is not None:
            oracle = OracleInit(expert_action_plan(dataset, idx[sl], process, cfg.plan_config.horizon,
                                                   cfg.plan_config.action_block))
        prop = None
        if head is not None:
            from .proposal import ProposalInit

            prop = ProposalInit(head, model, proposal_mode, n_envs=len(sl))
        recorder = None
        if record:
            recorder = PlanRecorder(model, len(sl), cfg.plan_config.horizon, cfg.plan_config.action_block,
                                    cfg.eval.eval_budget, edits=[PlanningFovea(fovea)] if fovea is not None else (),
                                    start_facts=facts_at_start(LABEL_FACTS.values()))
        world.set_policy(make_policy(painter, tracker, auditor, oracle, recorder, prop))
        metrics = world.evaluate(
            dataset=dataset, start_steps=start["step_idx"][sl].tolist(), goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget, episodes_idx=start[ep_col][sl].tolist(),
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
            video=(Path(video_dir) / f"batch{b // batch}") if video_dir is not None and (b == 0 or only is not None) else None,
        )
        if recorder is not None:
            recorder.finish(world.infos)
            r = recorder.result()
            records.append({"position": sl[r.pop("env")], **r})
            if record_sink is not None:
                record_sink(records[-1])
            succ += list(recorder.success_step > 0)
        else:
            succ += list(np.asarray(metrics["episode_successes"]).astype(bool))
        if auditor is not None:
            auditor.finish()
            if cfg.eval.goal_offset_steps == cfg.plan_config.horizon * cfg.plan_config.action_block:
                auditor.finish_end(world.infos)  # else the audit's goal frame is not the planner's goal
            audits.append(auditor.result())
        if prop is not None and proposal_mode == "init":
            prop_audits.append(prop.audit_result())
        if tracker is not None:
            reach_cm.append(tracker.min_cm.copy())
            first_contact.append(tracker.first_contact.copy())
        p_end, y_end = final_cube_pose(world, len(sl), log)
        end_pos.append(p_end)
        end_yaw.append(y_end)
        getattr(world, "close", lambda: None)()
        del world
        log(f"  batch {b // batch}: running success {np.mean(succ):.3f} ({len(succ)} episodes, {time.time() - t0:.0f}s)")

    facts = episode_facts(start["observation"], start["privileged_block_0_yaw"], goal["privileged_block_0_yaw"],
                          start["privileged_block_0_pos"], goal["privileged_block_0_pos"])
    every = {"row": idx, "episode": np.asarray(start[ep_col]), "start_step": np.asarray(start["step_idx"]), **facts}
    out = {**{k: np.asarray(v)[pos] for k, v in every.items()}, "position": pos,
           "success": np.array(succ), "seconds": time.time() - t0}
    g_pos = np.asarray(goal["privileged_block_0_pos"]).reshape(len(idx), 3)[pos]
    g_yaw = np.asarray(goal["privileged_block_0_yaw"]).reshape(-1)[pos]
    end_pos, end_yaw = np.concatenate(end_pos), np.concatenate(end_yaw)
    out["final_dist_cm"] = 100 * np.linalg.norm(end_pos - g_pos, axis=1)
    out["final_yaw_err_deg"] = np.degrees(fold(end_yaw - g_yaw, np.pi / 2))
    if records:
        del out["final_dist_cm"], out["final_yaw_err_deg"]
        out["record"] = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    if reach_cm:
        out["min_reach_cm"] = np.concatenate(reach_cm)
        out["first_contact_step"] = np.concatenate(first_contact)
    for k in (audits[0] if audits else {}):
        out[k] = np.concatenate([a[k] for a in audits])
    for k in (prop_audits[0] if prop_audits else {}):
        out[k] = np.concatenate([a[k] for a in prop_audits])
    return out


def pick_video_episodes(facts: dict, n_turn: int = 3, n_move: int = 3) -> list[int]:
    """Fixed positions in the seed-42 list for videos: the first episodes that need a turn,
    then the first that need a move but no turn. Same for every arm (data only)."""
    m = subset_masks(facts["move_cm"], facts["goal_yaw_change_deg"])
    turn = np.flatnonzero(m["turn_needed"])[:n_turn]
    move = np.flatnonzero(m["must_move"] & ~m["turn_needed"])[:n_move]
    return sorted(int(i) for i in np.concatenate([turn, move]))


def write_episodes_csv(res: dict, path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        end = [c for c in ("final_dist_cm", "final_yaw_err_deg") if c in res]
        aud = [c for c in (*AUDIT_COLS, *PROPOSAL_AUDIT_COLS) if c in res]
        w.writerow(["row", "episode", "start_step", "success", "rel_yaw_deg", "goal_yaw_change_deg",
                    "move_cm", "lifted_at_start", "contact_at_start", *end, *aud])
        for i in range(len(res["row"])):
            w.writerow([int(res["row"][i]), int(res["episode"][i]), int(res["start_step"][i]), int(res["success"][i]),
                        f"{res['rel_yaw_deg'][i]:.1f}", f"{res['goal_yaw_change_deg'][i]:.1f}",
                        f"{res['move_cm'][i]:.1f}", int(res["lifted_at_start"][i]), int(res["contact_at_start"][i]),
                        *(f"{res[c][i]:.1f}" for c in end), *(f"{res[c][i]:.4g}" for c in aud)])
