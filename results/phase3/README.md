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

## Why IDM still fails on "no contact" episodes (diagnosis, 2026-12-18)

**The question.** With IDM, planning succeeds 82–87% of the time when the gripper already touches the cube at the start, but only 21–40% when it doesn't (idm s0–s2, must-move episodes). 24 of those 43 no-contact episodes fail on all three seeds. Is that the planner running out of steps, the planner failing to find a good plan, or the model itself being wrong? Three checks on idm-s0's 43 no-contact, not-lifted must-move episodes (same seed, same episodes):

1. **More steps don't help.** Planning budgets of 50, 100 and 150 env steps give exactly the same outcome, episode for episode: 12/43 succeed (27.9%). The 31 failures end as far from the goal as they started (median 19.0 cm).
2. **The arm goes to the cube and stalls.** A tracker (`ReachTracker` in `src/jepa_research/cube_planning.py`) records the closest gripper-to-cube distance and the first contact step from the simulator's own state.
   - The 12 successes all touch the cube, at about step 3–4.
   - The 31 failures get close (median closest 3.9 cm; 87% come within 6 cm) and half of them touch it (first contact around step 14), yet the cube does not end up moved.
3. **The model rates its own wrong plans above the real one.** For each episode we took the expert's 25 recorded actions from the same start. Their real end state *is* the goal frame. We scored them with the planner's own cost (how far the dreamed final note is from the goal note) and compared that with the plan CEM settled on.
   - The expert plan scored **worse than CEM's plan in 40 of 43 episodes (93%)**, with median cost 2.55 vs 1.17. Doing nothing scores about 270, so both are far better than standing still.
   - This holds for successes (11/12) and failures (29/31) alike.

**What that means, in plain words.**
- The search is not the problem: CEM does find plans the model likes *more* than the real answer.
- The problem is that the model's dream can be fooled. Some action sequences make the dreamed future look like the goal without doing what the goal needs in the real world, and the planner, which is built to find whatever the model scores best, finds exactly those.
- When that fooling plan happens to also work physically (cube already in hand), we succeed. When it needs a real grasp or push, the fooling plan approaches the cube but never does the hard part.
- This is a known failure for planners on learned models: the optimizer exploits the model's errors.

**What it points to.** Fixes that make the dream harder to fool:
- a model that sees contact clearly (fovea #58, body + contact gate #56);
- keeping imagined notes on the manifold of real ones (snap-back #59);
- trusting the dream less where it is unreliable (precision #60).

A bigger CEM, by itself, would likely make things worse, since it would find even better fooling plans.

Scripts: `scripts/diag/contact_budget.py`, `scripts/diag/expert_vs_cem_cost.py`. Raw numbers: `results/phase3/eval/diag/`. Caveat: one checkpoint (idm-s0) and 43 episodes; the expert's actions are scored after the planner's action normalisation and grouped 5 env steps per model step, as the planner does.
