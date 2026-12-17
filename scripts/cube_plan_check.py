"""Phase 1 planning check on OGBench Cube: does the published LeWM model's planner fail
more often when rotation matters?

Runs LeWM's own evaluation protocol (third_party/le-wm/eval.py + config/eval/cube.yaml:
start from a recorded expert state, goal = the state 25 steps later, 50-step budget,
CEM planner, success = cube within 4 cm of its goal), but on more episodes, and saves
one row per episode with facts about the start and goal, so we can ask *which*
episodes fail:

  - rel_yaw_deg: angle between the gripper's fingers and the cube's faces at the start
    (0 = aligned, 45 = worst; uses the 180-deg gripper and 90-deg cube symmetries)
  - goal_yaw_change_deg: how much the cube must turn between start and goal
  - move_cm: how far the cube must move
  - lifted / in_contact at start (is the cube already held?)

Run on a GPU box from the repo root:
    python scripts/cube_plan_check.py --num-eval 200 --policy quentinll/lewm-cube
    python scripts/cube_plan_check.py --num-eval 200 --policy random
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import hdf5plugin  # noqa: F401  (Blosc filter for the recordings)
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
LEWM = ROOT / "third_party" / "le-wm"
sys.path.insert(0, str(LEWM))


def fold(angle, period):
    """Distance to the nearest multiple of `period`, in [0, period/2]."""
    a = np.mod(angle, period)
    return np.minimum(a, period - a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="quentinll/lewm-cube")
    ap.add_argument("--num-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=25, help="episodes run at once (each is a simulator process)")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".stable-wm"))
    ap.add_argument("--out", default="results/phase1/cube_planning")
    args = ap.parse_args()

    import hydra
    import stable_worldmodel as swm
    from sklearn import preprocessing
    import eval as lewm_eval  # third_party/le-wm/eval.py (helpers only; its main is not run)

    with initialize_config_dir(config_dir=str(LEWM / "config" / "eval"), version_base=None):
        cfg = compose(config_name="cube", overrides=[
            f"eval.num_eval={args.num_eval}", f"seed={args.seed}", f"policy={args.policy}",
            "eval.dataset_name=cube_single_expert", f"+cache_dir={args.cache_dir}",
        ])

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    cfg.world.num_envs = args.batch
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
    if args.policy != "random":
        model = swm.wm.utils.load_pretrained(args.policy).to("cuda").eval()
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

    # Run in batches: each episode is a separate simulator process, and 200 at once
    # exhausted the 16 GB machine. Each batch gets a fresh World and policy.
    out = Path(args.out)
    (out / "videos").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    succ = []
    for b in range(0, len(idx), args.batch):
        sl = slice(b, b + args.batch)
        world = swm.World(**cfg.world, image_shape=(224, 224))
        world.set_policy(make_policy())
        metrics = world.evaluate(
            dataset=dataset, start_steps=start["step_idx"][sl].tolist(), goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget, episodes_idx=start[ep_col][sl].tolist(),
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
            video=(out / "videos" / f"batch{b // args.batch}") if args.policy != "random" and b == 0 else None,
        )
        succ += list(np.asarray(metrics["episode_successes"]).astype(bool))
        getattr(world, "close", lambda: None)()
        del world
        print(f"  batch {b // args.batch}: running success {np.mean(succ):.3f} ({len(succ)} episodes, {time.time() - t0:.0f}s)", flush=True)
    secs = time.time() - t0
    succ = np.array(succ)

    obs = np.asarray(start["observation"]).reshape(len(idx), -1)
    eff_yaw = np.arctan2(obs[:, 16], obs[:, 15])
    s_yaw = np.asarray(start["privileged_block_0_yaw"]).reshape(-1)
    g_yaw = np.asarray(goal["privileged_block_0_yaw"]).reshape(-1)
    s_pos = np.asarray(start["privileged_block_0_pos"]).reshape(len(idx), 3)
    g_pos = np.asarray(goal["privileged_block_0_pos"]).reshape(len(idx), 3)
    rel_yaw = np.degrees(fold(eff_yaw - s_yaw, np.pi / 2))
    yaw_change = np.degrees(fold(g_yaw - s_yaw, np.pi / 2))
    move_cm = 100 * np.linalg.norm(g_pos - s_pos, axis=1)
    lifted = s_pos[:, 2] > 0.03
    contact = obs[:, 18] > 0.5

    name = "random" if args.policy == "random" else "lewm"
    with open(out / f"episodes_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "episode", "start_step", "success", "rel_yaw_deg", "goal_yaw_change_deg",
                    "move_cm", "lifted_at_start", "contact_at_start"])
        for i in range(len(idx)):
            w.writerow([int(idx[i]), int(start[ep_col][i]), int(start["step_idx"][i]), int(succ[i]),
                        f"{rel_yaw[i]:.1f}", f"{yaw_change[i]:.1f}", f"{move_cm[i]:.1f}",
                        int(lifted[i]), int(contact[i])])
    print(f"[{name}] success {succ.mean():.3f} over {len(succ)} episodes in {secs:.0f}s")


if __name__ == "__main__":
    main()
