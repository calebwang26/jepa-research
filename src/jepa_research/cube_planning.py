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
from .lewm import LEWM_DIR

MOVE_CM = 4.0
TURN_DEG = 5.0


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
    out = {}
    success = np.asarray(success, bool)
    for name, mask in subset_masks(facts["move_cm"], facts["goal_yaw_change_deg"]).items():
        out[f"plan/{name}/success"] = float(success[mask].mean()) if mask.any() else float("nan")
        out[f"plan/{name}/n"] = int(mask.sum())
    return out


def run_planning(policy: str, num_eval: int = 200, seed: int = 42, batch: int = 25,
                 cache_dir: str | None = None, dataset_name: str = "cube_single_expert",
                 video_dir: Path | None = None, log=print, only=None) -> dict:
    """Plan `num_eval` episodes. policy: 'random', a HF repo id, or a path to a .pt
    with config.json next to it. Returns per-episode arrays (success + facts).
    only: positions in the sampled list to run (default all). With `only`, every
    batch is filmed into video_dir/batch<b>/env_<i>.mp4; otherwise just the first."""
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

    def make_policy():
        # A fresh planner per batch: the policy keeps internal state (planned-action
        # queue, frame history), and reusing it across batches lowered success
        # (68% -> 54% on the same 50 episodes).
        if model is None:
            return swm.policy.RandomPolicy()
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        return swm.policy.WorldModelPolicy(solver=solver, config=swm.PlanConfig(**cfg.plan_config),
                                           process=process, transform=transform)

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
    succ = []
    pos = np.arange(len(idx)) if only is None else np.asarray(only, dtype=int)
    for b in range(0, len(pos), batch):
        sl = pos[b : b + batch]
        world = swm.World(**cfg.world, image_shape=(224, 224))
        world.set_policy(make_policy())
        metrics = world.evaluate(
            dataset=dataset, start_steps=start["step_idx"][sl].tolist(), goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget, episodes_idx=start[ep_col][sl].tolist(),
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
            video=(Path(video_dir) / f"batch{b // batch}") if video_dir is not None and (b == 0 or only is not None) else None,
        )
        succ += list(np.asarray(metrics["episode_successes"]).astype(bool))
        getattr(world, "close", lambda: None)()
        del world
        log(f"  batch {b // batch}: running success {np.mean(succ):.3f} ({len(succ)} episodes, {time.time() - t0:.0f}s)")

    facts = episode_facts(start["observation"], start["privileged_block_0_yaw"], goal["privileged_block_0_yaw"],
                          start["privileged_block_0_pos"], goal["privileged_block_0_pos"])
    every = {"row": idx, "episode": np.asarray(start[ep_col]), "start_step": np.asarray(start["step_idx"]), **facts}
    return {**{k: np.asarray(v)[pos] for k, v in every.items()}, "position": pos,
            "success": np.array(succ), "seconds": time.time() - t0}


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
        w.writerow(["row", "episode", "start_step", "success", "rel_yaw_deg", "goal_yaw_change_deg",
                    "move_cm", "lifted_at_start", "contact_at_start"])
        for i in range(len(res["row"])):
            w.writerow([int(res["row"][i]), int(res["episode"][i]), int(res["start_step"][i]), int(res["success"][i]),
                        f"{res['rel_yaw_deg'][i]:.1f}", f"{res['goal_yaw_change_deg'][i]:.1f}",
                        f"{res['move_cm'][i]:.1f}", int(res["lifted_at_start"][i]), int(res["contact_at_start"][i])])
