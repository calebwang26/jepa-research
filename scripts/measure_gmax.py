"""Measure SUR's growth ceiling g_max from the REAL Cube simulator (brief 5.5).

Rule: the dream may not be more chaotic than reality. So we ask reality how
fast a small nudge grows, using the same yardstick SUR uses on the dream:

  1. Record real Cube trajectories with OGBench's scripted expert (the same kind
     of policy that recorded the training data) plus action noise.
  2. At sampled moments, save the exact simulator state (joint positions and
     velocities), then check determinism: restoring it and replaying the same
     actions must reproduce the recording.
  3. Nudge ONE part of the state (one arm joint, the gripper, the cube's x/y/z or
     yaw, one velocity) by a small fraction of its usual spread, replay the same
     actions, and measure how far the observation moved after one dream step
     (5 env steps, LeWM's frameskip) and after two (10 env steps).
  4. Same formula as SUR: r(k) = shift(k) / spread(k) with observations
     standardized per dimension, and g = r(2) / r(1).

The distribution of g over states and nudged parts is reality's growth. We
propose g_max = its 95th percentile (our choice): the dream may amplify a nudge
as much as reality does in 95% of real cases, but not more.

Caveat, stated in the results: SUR nudges latent slots, this nudges physical
state parts. The two only share units through "fraction of usual spread".

  uv run python scripts/measure_gmax.py --episodes 20 --out results/phase3/gmax
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import ogbench  # noqa: F401  (registers the envs)
import pandas as pd
from ogbench.manipspace import lie
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

FRAMESKIP = 5      # env steps per dream step (LeWM Cube)
FULL = mujoco.mjtState.mjSTATE_INTEGRATION  # everything mj_step reads: qpos, qvel, act, warm-start, ctrl, mocap
HORIZON = 2        # dream steps SUR measures (horizons {1, 2})


def make_env():
    env = gym.make("cube-single-v0", mode="data_collection", max_episode_steps=10**6)
    return env, env.unwrapped


def record(env, u, episodes: int, steps: int, noise: float, seed: int):
    """Expert + noise trajectories. Returns per-step qpos, qvel, actions, observations."""
    rng = np.random.default_rng(seed)
    oracle = CubeMarkovOracle(env=u, min_norm=0.4)
    eps = []
    for e in range(episodes):
        ob, info = env.reset(seed=seed + e)
        np.random.seed(seed + e)  # the oracle samples its final pose with np.random
        oracle.reset(ob, info)
        qp, qv, S, A, O = [], [], [], [], []
        for _ in range(steps):
            a = oracle.select_action(ob, info)
            a = np.clip(a + noise * rng.standard_normal(a.shape), -1, 1)
            qp.append(u.data.qpos.copy()), qv.append(u.data.qvel.copy()), A.append(a), O.append(ob.copy())
            S.append(get_full(u))
            ob, _, _, _, info = env.step(a)
        O.append(ob.copy())
        eps.append(dict(qpos=np.array(qp), qvel=np.array(qv), full=np.array(S), act=np.array(A), obs=np.array(O)))
    return eps


def get_full(u):
    """Full state of the sim AND of the IK controller's private sim copy (it keeps
    memory between steps; without it replays drift by ~1e-4 per step)."""
    out = []
    for m, d in ((u.model, u.data), (u._ik._model, u._ik._data)):
        st = np.empty(mujoco.mj_stateSize(m, FULL))
        mujoco.mj_getState(m, d, st, FULL)
        out.append(st)
    return np.concatenate(out)


def set_full(u, full):
    n = mujoco.mj_stateSize(u.model, FULL)
    mujoco.mj_setState(u.model, u.data, full[:n], FULL)
    mujoco.mj_setState(u._ik._model, u._ik._data, full[n:], FULL)
    mujoco.mj_forward(u._ik._model, u._ik._data)


def replay(env, u, full, qpos, qvel, actions):
    """Restore the FULL simulator state (env.set_state alone misses the solver
    warm-start and the IK solver's memory, which made replays differ by ~4e-3), put in the possibly nudged
    qpos/qvel, apply the actions, return the observation every FRAMESKIP steps."""
    set_full(u, full)
    u.data.qpos[:] = qpos
    u.data.qvel[:] = qvel
    mujoco.mj_forward(u.model, u.data)
    out = []
    for i, a in enumerate(actions, 1):
        ob, *_ = env.step(a)
        if i % FRAMESKIP == 0:
            out.append(ob.copy())
    return np.array(out)


def nudges(u, qpos_std, qvel_std):
    """The state parts we nudge: name -> function(qpos, qvel, eps) -> (qpos, qvel)."""
    cube = u.model.jnt_qposadr[mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_JOINT, "object_joint_0")]
    cube_v = u.model.jnt_dofadr[mujoco.mj_name2id(u.model, mujoco.mjtObj.mjOBJ_JOINT, "object_joint_0")]
    out = {}

    def qpos_nudge(i):
        def f(qp, qv, eps):
            qp = qp.copy()
            qp[i] += eps * qpos_std[i]
            return qp, qv
        return f

    def qvel_nudge(i):
        def f(qp, qv, eps):
            qv = qv.copy()
            qv[i] += eps * max(qvel_std[i], 1e-3)
            return qp, qv
        return f

    for j in range(6):
        out[f"arm_joint{j}"] = qpos_nudge(j)
        out[f"arm_vel{j}"] = qvel_nudge(j)
    out["gripper_driver_r"] = qpos_nudge(6)
    out["gripper_driver_l"] = qpos_nudge(10)
    for k, ax in enumerate("xyz"):
        out[f"cube_{ax}"] = qpos_nudge(cube + k)
        out[f"cube_vel_{ax}"] = qvel_nudge(cube_v + k)

    def cube_yaw(qp, qv, eps):
        qp = qp.copy()
        q = qp[cube + 3 : cube + 7]  # wxyz
        rot = lie.SO3.from_z_radians(eps * np.pi / 2) @ lie.SO3(wxyz=q)  # spread of yaw: a quarter turn
        qp[cube + 3 : cube + 7] = rot.wxyz
        return qp, qv

    out["cube_yaw"] = cube_yaw
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--every", type=int, default=25, help="sample a start state every N env steps")
    ap.add_argument("--noise", type=float, default=0.1, help="action noise std on top of the expert")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.05], help="nudge sizes, fraction of std")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/phase3/gmax")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env, u = make_env()
    eps_data = record(env, u, args.episodes, args.steps, args.noise, args.seed)
    all_obs = np.concatenate([e["obs"] for e in eps_data])
    obs_std = all_obs.std(0) + 1e-6
    qpos_std = np.concatenate([e["qpos"] for e in eps_data]).std(0)
    qvel_std = np.concatenate([e["qvel"] for e in eps_data]).std(0)
    parts = nudges(u, qpos_std, qvel_std)
    L = FRAMESKIP * HORIZON

    rows, det = [], []
    for ei, e in enumerate(eps_data):
        for t in range(0, args.steps - L, args.every):
            qp, qv, full, acts = e["qpos"][t], e["qvel"][t], e["full"][t], e["act"][t : t + L]
            base = replay(env, u, full, qp, qv, acts)
            recorded = e["obs"][t + FRAMESKIP : t + L + 1 : FRAMESKIP]
            again = replay(env, u, full, qp, qv, acts)
            det.append((np.abs(again - base).max(), np.abs(base - recorded).max()))
            for name, f in parts.items():
                for eps in args.eps:
                    qp2, qv2 = f(qp, qv, eps)
                    moved = replay(env, u, full, qp2, qv2, acts)
                    d = np.linalg.norm((moved - base) / obs_std, axis=1)  # (HORIZON,)
                    rows.append(dict(episode=ei, t=t, part=name, eps=eps, d1=d[0], d2=d[1]))

    df = pd.DataFrame(rows)
    # SUR's yardstick: r(k) = shift(k) / spread(k); spread of standardized obs at each horizon
    starts = [(e["obs"], t) for e in eps_data for t in range(0, args.steps - L, args.every)]
    spread = [
        np.sqrt((np.array([o[t + k * FRAMESKIP] for o, t in starts]) / obs_std).var(0).sum())
        for k in (1, 2)
    ]
    df["g"] = (df.d2 / spread[1]) / (df.d1 / spread[0]).where(df.d1 > 1e-9)
    df.to_csv(out / "samples.csv", index=False)

    q = lambda s: s.quantile([0.5, 0.9, 0.95, 0.99]).round(2).tolist()  # noqa: E731
    lines = [
        "# g_max from the real Cube simulator",
        "",
        f"{args.episodes} expert+noise episodes (noise {args.noise}), start state every {args.every} steps, "
        f"{len(parts)} state parts nudged, sizes {args.eps} x std. Dream step = {FRAMESKIP} env steps.",
        "",
        "Determinism, max |obs difference| over all start states:",
        f"- replay vs replay (what the measurement relies on): {max(d[0] for d in det):.1e}",
        f"- replay vs the original recording: {max(d[1] for d in det):.1e}. Not zero, and expected: after"
        " mj_step, MuJoCo's site positions are one sub-step stale and the controller reads them;"
        " a restore recomputes them fresh. Contact (e.g. a grasp closing) can blow that ~1e-4 difference up, which is itself a sign of how chaotic real contact is.",
        f"Spread of standardized obs at +1 / +2 dream steps: {spread[0]:.2f} / {spread[1]:.2f}",
        "",
        "## Growth g = r(2)/r(1), quantiles [50%, 90%, 95%, 99%]",
        "",
        "| nudge size | all parts | cube parts | arm + gripper parts |",
        "|---|---|---|---|",
    ]
    for eps, g in df.groupby("eps"):
        cube = g[g.part.str.startswith("cube")].g.dropna()
        arm = g[~g.part.str.startswith("cube")].g.dropna()
        lines.append(f"| {eps} | {q(g.g.dropna())} | {q(cube)} | {q(arm)} |")
    lines += ["", "## Per part (median g, 95th pct g), smallest nudge", "", "| part | median | p95 |", "|---|---|---|"]
    small = df[df.eps == min(args.eps)]
    for name, g in small.groupby("part"):
        lines.append(f"| {name} | {g.g.median():.2f} | {g.g.quantile(0.95):.2f} |")
    gmax = small.g.dropna().quantile(0.95)
    lines += ["", f"**Proposed g_max = {gmax:.2f}** (95th percentile of real growth, smallest nudge)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
