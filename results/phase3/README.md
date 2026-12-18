# Phase 3 results (draft: filled in as runs are scored)

The full table is `eval/summary.md` (rebuilt after every scored run). Before/after videos: `eval/videos/<arm>.mp4`.

## What was measured

Every run is scored the same way (`scripts/eval_run.py`) on episodes the model never trained on:

- **Planning** (what we actually care about): the LeWM Cube protocol. 200 fixed episodes (seed 42), a goal 25 steps ahead, and success means the cube ends within 4 cm of the goal. Also reported on two harder subsets: episodes where the cube must move (125) and where it must also turn (48).
- **Probes**: how much a simple reader can recover from the model's notes. Headline: rotation (gripper yaw, cube yaw, relative yaw).
- **Dream drift**: imagine 10 steps ahead from 3 real frames with the real actions, then compare with what really happened. Two rulers:
  - *normalized*: note error divided by the spread of that run's own notes;
  - *physical*: a linear reader (fitted on separate episodes) turns notes into cube position. `pos_self_cm` = how much the imagination drifts (used for the drift rule); `pos_cm` = how wrong the imagined cube position ends up (what a planner experiences); `reader` = how well position can be read at all.
- **Drift rule (CLAUDE.md)**: if probes improve but drift gets worse, the arm has not won. Checked with both rulers.

- **Rotation-aware planning**: OGBench's success ignores which way the cube faces. So we also report `pose<d>`: within 4 cm AND the cube's final yaw within d degrees of the goal's (folded to the cube's 90° symmetry, so the error runs 0–45° and a random guess averages 22.5°). On the turn episodes we also report the final yaw error next to what doing nothing would leave (13.6° median).

## First result: plain SIGReg vs SIGReg + IDM (3 seeds each, scored 2026-12-18)

The two baselines SUR must beat. Mean ± 95% CI over seeds 0–2.

| | plain | + IDM |
|---|---|---|
| plans: all episodes | 64.7 ± 8.0% | 78.5 ± 6.6% |
| plans: cube must move | 43.5 ± 12.8% | 65.6 ± 10.5% |
| plans: cube must also turn | 25.0 ± 9.0% | 61.1 ± 15.8% |
| ...and ends up facing the right way (±15°) | 18.1 ± 3.0% | 53.5 ± 15.8% |
| final yaw error on turn episodes (median; doing nothing = 13.6°) | 14.2° | 6.1° |
| cube yaw readable from the notes (R², linear) | −0.14 | 0.65 |
| imagination drift after 10 steps (`pos_self_cm`) | 1.47 ± 0.33 cm | 2.43 ± 0.52 cm |
| how precisely position can be read (`reader`) | 2.43 cm | 1.06 cm |
| imagined cube position vs truth after 10 steps (`pos_cm`) | 2.46 cm | 2.52 cm |

In plain words:
- **Plain SIGReg cannot turn the cube.** Its notes barely record which way the cube faces (R² below 0), so the planner can't tell a turned cube from an unturned one. On turn episodes it ends no closer in angle than doing nothing.
- **IDM fixes that.** IDM is the extra job of guessing the action from two frames. Turning the cube needs particular actions, so the notes are pushed to record the cube's angle. Turn success goes from 25% to 61%, and the gain holds on every seed.
- **The price is drift.** IDM's imagination wanders about 1 cm more over 10 steps. But its notes pin position down more than twice as precisely, so the imagined cube ends up equally far from the truth either way.
- **The bar for SUR**, by the drift rule: plan at least as well as +IDM without drifting more than it (`pos_self_cm` k10 ≈ 2.4 cm).

## Notes for the write-up

- idm-sur-s0 reads position far better than sigreg-none-s0 (reader floor 1.10 vs 2.51 cm) but its imagination drifts more (2.73 vs 1.58 cm), so the two end up about equal against the truth (2.73 vs 2.55 cm), while it plans much better (73% vs 66%). Plain IDM shows the same pattern on all 3 seeds (table above), so it comes from IDM, not SUR.

## Caveats

- 5 training epochs per run; our own protocol, not a published benchmark.
- Extra arms have one seed only.
- The "sur" (old rule) runs: SUR's weight hit 0 by about step 4k, so they are effectively not SUR. The real SUR arms are "surleaky".
