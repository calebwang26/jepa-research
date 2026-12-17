# Phase 1 headroom checks on published LeWM models

Produced by `scripts/headroom_pretrained.py`. No training involved.

## Two-Room (`quentinll/lewm-tworooms`): healthy, no headroom

The scene contains only the agent (a red dot), the walls and the door. **The target is not drawn**; LeWM receives the goal as a separate image. So low scores for `pos_target` / `distance_to_target` are expected and say nothing about the model.

- **Agent position is fully in the note:** linear probe R² 0.996 / 0.985 (x / y). An untrained copy of the same network gets 0.83 / 0.85, so training adds real information on top of what the raw architecture keeps.
- **Agent velocity**, read from two consecutive notes: R² 0.93 / 0.81 (untrained: 0.27 / 0.37).
- **No collapse:** effective rank 115 of 192, zero dead slots. The spectrum has a plateau of ~95 strong directions, then a sharp drop.
- **Nothing wasted:** 98.6% of the note's variation is predictable from the agent's position alone (k-nearest-neighbours, held-out episodes). So the many active slots are all re-describing one thing, the agent's position. They are not tracking noise.
- **Layer under the note (CLS token):** rank 65 vs 115 for z, but the same probe scores and 99.2% explained by position. The projector spreads the same information over more directions. That's not hidden collapse.

**Verdict for Two-Room: NO-GO.** This world has one moving thing, so there's nothing small to lose and no long-range dependency. That fits Strohm et al. (2610.03137): LeWM's trouble shows up with several small objects and a mostly still frame. Two-Room stays useful as an easy control environment.

## PushT (`quentinll/lewm-pusht`): mostly healthy, weaker on fast-changing details

Column meanings are inferred, not documented. `state` = [agent x, agent y, block x, block y, block angle, agent vx, agent vy]. `proprio` = state[0,1,5,6] (their probe scores are identical). Run on AWS (g5.xlarge, ~15 min of compute in total).

| What | From one note | From two notes in a row |
|---|---|---|
| Agent position | R² 0.96 / 0.94 | 0.97 / 0.95 |
| Block position | 0.98 / 0.97 | 0.98 / 0.98 |
| Block angle (sin / cos) | 0.90 / 0.92 | 0.90 / 0.92 |
| Agent velocity | 0.17 / 0.22 (one image can't show speed) | **0.63 / 0.58** |
| Block rotation over one step (Δsin / Δcos) | | **0.67 / 0.69** |
| Agent movement over one step (Δx / Δy) | | 0.87 / 0.85 |

- **No collapse:** effective rank 116/192, zero dead slots. An untrained network scores ≤ 0.26 on everything, so what's there is learned.
- **Where it's weaker:** quantities that change fast or are subtle, namely the agent's velocity (~0.6) and the block's rotation (~0.68). Positions are near-perfect.
- **Hint of loss between layers (P4-style):** the block angle is more readable from the layer *under* the note (CLS: 0.958 / 0.950) than from the note the planner uses (z: 0.896 / 0.919). The projector throws away a little angle information.
- **How much of the note is about the physical state:** 56% (CLS layer: 71%), from a nearest-neighbour fit on the standardized 7-number state. **Treat this as a lower bound, not a finding.** Nearest-neighbour fits get worse in 7 dimensions with ~10k frames; Two-Room scored 98.6% with only 2 dimensions. It needs a stronger estimator before we conclude anything.

**Verdict for PushT: borderline, not a clear GO.** By the brief's rule (probes fail meaningfully, or rank clearly below the latent size), the standard PushT model passes. The weak spots (velocities, rotation, angle lost by the projector) are real but modest. Consistent with the paper: this model already succeeds 98% of the time on PushT.

## Phase 1 (pretrained) conclusion

The published models on their own benchmarks show **no large headroom**. That's what we expected from Strohm et al.: LeWM's failure shows up when **little of the frame moves and objects are small** (SLIM-style). Long-horizon memory can't be tested on these models at all (3-note window). So the GO/NO-GO decision now depends on two environments we have to build and train on: **SLIM-style** and the **cue task**.

## OGBench Cube (published `quentinll/lewm-cube`)

Data: `cube_single_expert` (10,000 episodes × 201 steps, 224 px); 500 episodes probed, every 5th frame. Sample frames: `cube/sample_frames.png`. The cube is only about 10–15 px wide in the image.

**Readable (R² ≈ 0.9–0.99):** cube position (0.99), gripper position (0.97–0.99), how open the gripper is (0.92), gripper contact (0.83), and cube velocity from two notes (0.82–0.97).

**Not readable: rotation.** `scripts/cube_rotation_check.py` reruns the rotation probes with fair targets: gripper yaw ×2 because a two-finger gripper repeats every 180°, and cube yaw ×4 because a cube repeats every 90°. It also adds two nonlinear probes.

| target | linear | kNN | boosted trees |
|---|---|---|---|
| cube position x (control) | 0.991 | 0.969 | 0.953 |
| gripper open | 0.922 | 0.845 | 0.884 |
| gripper yaw cos(2θ) | 0.820 | 0.189 | 0.713 |
| gripper yaw sin(2θ) | −0.200 | −0.368 | −0.238 |
| cube yaw cos(4θ) | 0.184 | −0.224 | 0.024 |
| cube yaw sin(4θ) | −0.518 | −0.509 | −0.423 |
| gripper-vs-cube angle cos(4Δ) | 0.371 | 0.161 | 0.248 |
| gripper-vs-cube angle sin(4Δ) | −0.039 | −0.261 | −0.259 |

(z shown; CLS is only slightly better, e.g. cube yaw cos(4θ) 0.37 linear.) All targets vary a lot (std ≈ 0.7, including within an episode), so low scores aren't caused by targets that barely change.

**What this means:** the cube's rotation is essentially absent from the note, and the gripper's rotation is only half there (cos readable, sin not). Rotation is also weak below the projector (CLS), so it's lost in the encoder, not just the final layer. That makes it P3 (lossy), not P4 (hidden). Effective rank 126/192, no dead slots: the note is spread out but drops a small detail. This is exactly the failure SUR targets.

**Not yet shown:** that this hurts planning. Cube-single success only checks position, but a two-finger grasp works best when aligned with the cube's faces. Next check: run the planner and see whether its failures (about 26% per the LeWM paper) line up with bad gripper–cube alignment. The reverse probe (state explains 23% of z) uses kNN on 21 joint values and is not trusted.

**Verdict: first real GO signal** (a specific, measurable missing variable in a published model), pending the planning check.

## OGBench Cube: does the missing rotation hurt planning?

`scripts/cube_plan_check.py` follows LeWM's own evaluation protocol (start from a recorded expert state, goal = 25 steps later, 50-step budget, CEM planner, success = cube within 4 cm of goal) on 200 episodes, logging facts about each episode. Per-episode results are in `cube_planning/episodes_{lewm,random}.csv`.

**Sanity check first.** LeWM's unmodified `eval.py` (50 episodes, seed 42) gives **68%** for the published checkpoint (paper: ~74%), and our script gives 68–72% on the same 50 episodes. An earlier run of ours gave 50.5% because one planner was reused across batches; that bug is now fixed (a fresh planner and simulator for each batch).

| | LeWM planner | random actions |
|---|---|---|
| all 200 episodes | **61% ± 7** | 45% ± 7 |
| cube needn't move (≤ 4 cm, 75 episodes) | 100% | 100% |
| **cube must move (125 episodes)** | **38% ± 8** | 12% ± 6 |

A good part of the headline score is free: 75 of 200 test cases are already solved at the start.

**Among the 125 real cases, rotation matters a lot:**

| cube must turn by | LeWM success |
|---|---|
| ≤ 5° (77 episodes) | 51% |
| 5–15° (27) | 19% |
| > 15° (21) | 14% |

Holding fixed whether the cube is already in the gripper:

| cube already held? | no turn needed | turn > 5° needed |
|---|---|---|
| yes | **35/44 = 80%** | **4/26 = 15%** |
| no (must grasp first) | 4/33 = 12% | 4/22 = 18% |

Gripper misaligned with the cube's faces by more than 2° at the start: **0 of 15** succeed. Those cases all involve a cube still on the table, so this overlaps with "must grasp first".

**Reading:** with the cube already held, success falls from 80% to 15% when the goal needs the cube turned, which is exactly the variable the note doesn't hold. Grasping from the table is weak regardless (12–18%).

This is a correlation, not proof. Episodes needing a turn may also be harder in other ways the expert handles (re-grasping, placing). The causal test is the planned experiment: if SUR puts rotation back into the note, success on the "turn needed" cases should rise.

**Verdict: GO on Cube.** There is a specific missing variable (rotation), it's linked to a large planning loss, and there's clear room above the current score (38% on cases that need movement).
