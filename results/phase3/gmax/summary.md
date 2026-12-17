# g_max from the real Cube simulator

30 expert+noise episodes (noise 0.1), start state every 25 steps, 21 state parts nudged, sizes [0.01, 0.05] x std. Dream step = 5 env steps.

Determinism, max |obs difference| over all start states:
- replay vs replay (what the measurement relies on): 0.0e+00
- replay vs the original recording: 1.4e-01. Not zero, and expected: after mj_step, MuJoCo's site positions are one sub-step stale and the controller reads them; a restore recomputes them fresh. Contact (e.g. a grasp closing) can blow that ~1e-4 difference up, which is itself a sign of how chaotic real contact is.
Spread of standardized obs at +1 / +2 dream steps: 5.23 / 5.23

## Growth g = r(2)/r(1), quantiles [50%, 90%, 95%, 99%]

| nudge size | all parts | cube parts | arm + gripper parts |
|---|---|---|---|
| 0.01 | [1.0, 1.04, 1.19, 3.35] | [1.0, 1.0, 1.94, 4.27] | [0.9, 1.05, 1.13, 2.42] |
| 0.05 | [0.99, 1.04, 1.17, 3.16] | [1.0, 1.0, 1.92, 3.36] | [0.91, 1.05, 1.12, 2.52] |

## Per part (median g, 95th pct g), smallest nudge

| part | median | p95 |
|---|---|---|
| arm_joint0 | 0.99 | 1.27 |
| arm_joint1 | 0.98 | 1.16 |
| arm_joint2 | 0.98 | 1.13 |
| arm_joint3 | 0.97 | 1.32 |
| arm_joint4 | 0.08 | 0.28 |
| arm_joint5 | 1.00 | 1.01 |
| arm_vel0 | 0.83 | 1.16 |
| arm_vel1 | 0.99 | 1.12 |
| arm_vel2 | 0.98 | 1.10 |
| arm_vel3 | 0.97 | 1.16 |
| arm_vel4 | 0.10 | 0.50 |
| arm_vel5 | 1.00 | 1.01 |
| cube_vel_x | 1.00 | 1.00 |
| cube_vel_y | 1.00 | 1.00 |
| cube_vel_z | 1.94 | 3.23 |
| cube_x | 1.00 | 1.00 |
| cube_y | 1.00 | 1.00 |
| cube_yaw | 1.00 | 1.00 |
| cube_z | 1.00 | 1.02 |
| gripper_driver_l | 0.08 | 0.88 |
| gripper_driver_r | 0.08 | 0.86 |

**Proposed g_max = 1.19** (95th percentile of real growth, smallest nudge).

## How to read this

- **g = 1** means a nudge stays the same size from one dream step to the next. That is persistence, which SUR allows. **g > 1** means the nudge grows.
- Reality is mostly calm. Median g ≈ 1.0, and both 95th percentiles (1.19 and 1.17) agree across nudge sizes.
- The big tail (99th percentile ≈ 3) comes almost entirely from nudging the cube's **vertical velocity**: a cube in the air falls, and its landing point shifts.
- Some nudges *shrink* (g ≪ 1): the wrist joint and the gripper. The controller pulls them back to its target.
- **Caveat:** SUR nudges latent slots, and this nudges physical state parts. They share units only through "fraction of usual spread". This is the brief's rule ("the dream may not be more chaotic than reality"), not an exact equivalence.
- Horizon: one dream step = 5 env steps, and g compares step 2 with step 1. That matches SUR's horizons {1, 2}. Longer horizons (Phase 4) need a re-measure.
