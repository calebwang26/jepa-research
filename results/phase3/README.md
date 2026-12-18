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

## Notes for the write-up

- idm-sur-s0 reads position far better than sigreg-none-s0 (reader floor 1.10 vs 2.51 cm) but its imagination drifts more (2.73 vs 1.58 cm), so the two end up about equal against the truth (2.73 vs 2.55 cm), while it plans much better (73% vs 66%). Report it like that once the plain IDM rows arrive.

## Caveats

- 5 training epochs per run; our own protocol, not a published benchmark.
- Extra arms have one seed only.
- The "sur" (old rule) runs: SUR's weight hit 0 by about step 4k, so they are effectively not SUR. The real SUR arms are "surleaky".
