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

from .evaluation import fold
from .fovea import PlanningFovea
from .lewm import LEWM_DIR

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


class ReachTracker:
    """Records, per env and per env step, how close the gripper gets to the cube and whether it
    touches it, from the World's info dict (proprio_effector_pos, privileged_block_0_pos,
    proprio_gripper_contact: the same columns the dataset was recorded with). Diagnostic only:
    the policy never sees it. Answers "did the planner reach the cube at all?"."""

    def __init__(self, n: int):
        self.min_cm = np.full(n, np.inf)
        self.first_contact = np.full(n, -1)
        self.t = 0

    @staticmethod
    def _last(info, key):
        v = np.asarray(info[key], dtype=float)
        return v[:, -1] if v.ndim == 3 else v  # (n, hist, d) -> (n, d)

    @staticmethod
    def _key(info, name):  # the env's info says proprio/effector_pos, the dataset proprio_effector_pos
        for k in (name, name.replace("_", "/", 1)):
            if k in info:
                return k
        return None

    def __call__(self, info: dict) -> None:
        ee, cube, contact = (self._key(info, n) for n in ("proprio_effector_pos", "privileged_block_0_pos",
                                                           "proprio_gripper_contact"))
        if ee and cube:
            d = 100 * np.linalg.norm(self._last(info, ee) - self._last(info, cube), axis=1)
            self.min_cm = np.minimum(self.min_cm, d)
        if contact:
            c = self._last(info, contact).reshape(len(self.min_cm), -1)[:, 0] > 0.5
            self.first_contact[(self.first_contact < 0) & c] = self.t
        self.t += 1


def run_planning(policy: str, num_eval: int = 200, seed: int = 42, batch: int = 25,
                 cache_dir: str | None = None, dataset_name: str = "cube_single_expert",
                 video_dir: Path | None = None, log=print, only=None, distractor=None, fovea=None,
                 budget: int | None = None, track: bool = False) -> dict:
    """Plan `num_eval` episodes. policy: 'random', a HF repo id, or a path to a .pt
    with config.json next to it. Returns per-episode arrays (success + facts).
    only: positions in the sampled list to run (default all). With `only`, every
    batch is filmed into video_dir/batch<b>/env_<i>.mp4; otherwise just the first.
    distractor: a distractor.Distractor (the run's own) to paint on the planner's observation and
    goal images (PlanningPainter); None = clean frames.
    fovea: a fovea.Fovea (the run's own, I07). Required for a model trained with a fovea: the planner
    then gets each frame's crop centre from the simulator's live hand position, and the goal's from
    the goal row's RECORDED hand position (PlanningFovea).
    budget: env steps allowed per episode (default LeWM's 50). track: record per episode the
    closest gripper-cube distance and the first contact step (ReachTracker; diagnostic)."""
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
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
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

    class PaintedPolicy(swm.policy.WorldModelPolicy):
        """WorldModelPolicy whose info dict goes through `edits` first, in order: the distractor
        (PlanningPainter) on every frame, then the fovea centres (PlanningFovea)."""

        def __init__(self, edits, tracker=None, **kw):
            super().__init__(**kw)
            self.edits, self.tracker = edits, tracker

        def get_action(self, info_dict, **kw):
            if self.tracker is not None:
                self.tracker(info_dict)  # raw simulator state, before any edit
            for edit in self.edits:
                info_dict = edit(info_dict)
            return super().get_action(info_dict, **kw)

    def make_policy(painter=None, tracker=None):
        # A fresh planner per batch: the policy keeps internal state (planned-action
        # queue, frame history), and reusing it across batches lowered success
        # (68% -> 54% on the same 50 episodes).
        if model is None:
            return swm.policy.RandomPolicy()
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        kw = dict(solver=solver, config=swm.PlanConfig(**cfg.plan_config), process=process, transform=transform)
        edits = [e for e in (painter, PlanningFovea(fovea) if fovea is not None else None) if e is not None]
        if not edits and tracker is None:
            return swm.policy.WorldModelPolicy(**kw)
        return PaintedPolicy(edits, tracker, **kw)

    # Same start-state sampling as eval.py.
    ep_col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_ids = np.unique(dataset.get_col_data(ep_col))
    ep_len = lewm_eval.get_episodes_length(dataset, ep_ids)
    max_start = dict(zip(ep_ids, ep_len - cfg.eval.goal_offset_steps - 1))
    rows_ep = dataset.get_col_data(ep_col)
    valid = np.nonzero(dataset.get_col_data("step_idx") <= np.array([max_start[e] for e in rows_ep]))[0]
    g = np.random.default_rng(cfg.seed)
    idx = np.sort(valid[g.choice(len(valid) - 1, size=cfg.eval.num_eval, replace=False)])
    start = dataset.get_row_data(idx)
    goal = dataset.get_row_data(idx + cfg.eval.goal_offset_steps)

    # Batches: each episode is a separate simulator process, and 200 at once exhausted
    # a 16 GB machine. Each batch gets a fresh World and policy.
    if video_dir is not None:
        Path(video_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    succ, end_pos, end_yaw, reach_cm, first_contact = [], [], [], [], []
    pos = np.arange(len(idx)) if only is None else np.asarray(only, dtype=int)
    for b in range(0, len(pos), batch):
        sl = pos[b : b + batch]
        world = swm.World(**{**cfg.world, "num_envs": len(sl)}, image_shape=(224, 224))  # last batch may be smaller
        painter = None
        if distractor is not None and model is not None:
            painter = PlanningPainter(distractor, start[ep_col][sl], start["step_idx"][sl], cfg.eval.goal_offset_steps)
        tracker = ReachTracker(len(sl)) if track and model is not None else None
        world.set_policy(make_policy(painter, tracker))
        metrics = world.evaluate(
            dataset=dataset, start_steps=start["step_idx"][sl].tolist(), goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget, episodes_idx=start[ep_col][sl].tolist(),
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
            video=(Path(video_dir) / f"batch{b // batch}") if video_dir is not None and (b == 0 or only is not None) else None,
        )
        succ += list(np.asarray(metrics["episode_successes"]).astype(bool))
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
    if reach_cm:
        out["min_reach_cm"] = np.concatenate(reach_cm)
        out["first_contact_step"] = np.concatenate(first_contact)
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
        w.writerow(["row", "episode", "start_step", "success", "rel_yaw_deg", "goal_yaw_change_deg",
                    "move_cm", "lifted_at_start", "contact_at_start", *end])
        for i in range(len(res["row"])):
            w.writerow([int(res["row"][i]), int(res["episode"][i]), int(res["start_step"][i]), int(res["success"][i]),
                        f"{res['rel_yaw_deg'][i]:.1f}", f"{res['goal_yaw_change_deg'][i]:.1f}",
                        f"{res['move_cm'][i]:.1f}", int(res["lifted_at_start"][i]), int(res["contact_at_start"][i]),
                        *(f"{res[c][i]:.1f}" for c in end)])
