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

**Direct measurement of the exploitation (added the same day).**

> **Correction (same evening):** the table below comes from the first 60 episodes only. On all 200 episodes the effect is much smaller: after the first block, failures diverge about 2x more than successes. idm-s0: 7.9x vs 4.3x; idm-s1: 9.8x vs 4.5x. The 3-seed version, with confidence intervals, will replace this section. Treat the 60-episode numbers as a first look that overstated the effect.
- *Why the cost comparison alone wasn't enough.* The planner searches for the plan the model scores best, so on any imperfect model its plan will out-score almost any fixed plan, including the expert's. That is why item 3 above looked the same on successes and failures.
- *What we measured instead.* The planner's first plan runs whole for 25 steps before it re-plans. After each 5-step block of that plan, the planner audit compares two notes:
  - the note the model *dreamed* for that moment;
  - the note of the frame the simulator *really* produced.
- *The scale.* Distances are given in units of the model's own one-step error on the expert's actions (its typical error after a single prediction).

idm-s0, the first 60 of the 200 planning episodes, episodes still running at that point:

| after the plan's block | successes | failures |
|---|---|---|
| 1 (5 steps) | 1.6x | 18.7x |
| 2 (10 steps) | 4.1x | 34.8x |
| 3 (15 steps) | 7.9x | 92.6x |
| 5 (25 steps) | (all finished) | 186.5x |

Episodes counted: about 8 to 15 successes per block and 17 failures; successes drop out of later blocks because they finish early.

**What the table shows.**
- On the *expert's* actions, the dream stays close: 2.7x after 5 blocks.
- On the plans that *failed*, reality leaves the dream almost at once: 18.7x after the first 5 steps.
- So failures are plans that only work in the dream. The planner found actions outside what the model learned from, and the model mispredicted them as reaching the goal. That is exploitation of model error, measured directly.

These numbers are now computed for every scored run (`plan/audit/*` in metrics.json, five of them in summary.md):
- `plan/audit/expert_rank`: the share of episodes where the expert's plan beats CEM's on the model's own cost. Higher means the model ranks the true plan better.
- `plan/audit/gap_k1_over_onestep_failure`: how far reality leaves the dream after the first block on failed episodes.

## Slow block (seed 0): IDM + slow vs IDM, plain + slow vs plain (scored 2026-12-18)

- **IDM + slow (idm-slow-s0)** is better than idm-s0 on every row at n = 1: planning 79.0 / 66.4 / 62.5 vs 75.5 / 60.8 / 54.2, turn pose15 60% vs 48%, and drift pos_self 2.01 vs 2.53 cm, below all three IDM seeds.
  - **The planning gain alone is not significant.** Episode by episode, it solves 12 that idm-s0 does not and loses 5 (exact sign test p = 0.14).
  - **The drift drop is the firmer part.** On the 43 no-contact must-move episodes: 33% vs 21%.
  - Seeds 1 and 2 are training.
- **Plain + slow (none-slow-s0)** has the steadiest dream of any run (pos_self 1.08 cm), but plans worse than none-s0 (61.5 vs 66.0; 10 wins, 19 losses, p = 0.14). The note still carries no cube yaw, so steadier dreams don't help without IDM.

## Sleep and nap (seed 2), scored 2026-12-18

**What they are.** Both take the finished idm-s2 model, freeze its encoder, and train only the predictor for one more epoch.
- *Sleep* practises on the model's own open-loop dreams.
- *Nap* is the control: ordinary one-step training, no dreams.

**Result.** One more epoch of predictor-only training on a frozen encoder halves drift at unchanged planning:
- position drift 2.57 → 1.06 cm at k = 10, yaw 10.5 → 3.3°;
- open-loop dreams (sleep) add nothing over the one-step control (nap); nap matches or beats sleep on every row;
- n = 1, seed 2. Repeats on idm-s0/s1, none-s0/s1/s2 and idm-slow-s2 are training.

**Why that's surprising.** The drop is already there at the first step (2.09 → 0.86 cm at k = 1), so it isn't about errors piling up over a long dream. One candidate explanation, being checked now:
- During joint training, BatchNorm layers normalise with each batch's own statistics.
- The planner, the readers and the drift eval use the running statistics instead.
- The nap retrains the predictor on exactly the eval-mode notes, which would close that train/eval gap.

**BatchNorm gap: checked and rejected.** The original models predict *better* on the eval-mode notes than on batch-statistic notes (`scripts/diag/bn_gap.py`; raw numbers in `results/phase3/eval/diag/bn_gap_*`).
- Normalised one-step error: idm-s2 0.0128 eval mode vs 0.0163 batch statistics; none-s2 0.0038 vs 0.0073.
- The nap cut idm-s2's eval-mode error by 55% (to 0.0058), but its batch-statistic error by only 22% (to 0.0127).
- So part of the nap's gain is fitting the predictor to the exact, deterministic notes the planner sees.
- IDM's one-step error is 3.3x plain SIGReg's before the nap. "Predictor lag caused by IDM" stays a hypothesis until the plain-SIGReg naps are scored: if none-s2's error also halves, the effect is generic.

**Does IDM share anything with the predictor?** The IDM head does not use the action encoder: it reads two notes and outputs the raw action (`regularizers/aux.py`). But its second term (alpha_pid) trains the *predictor* directly, so that the predicted next note lets the head recover the action. During joint training the predictor therefore serves two losses; the nap trains it on prediction alone.

**Caution for the drift rule.** Planning didn't move (79.5 → 80.0) while drift halved. That weakens the assumed link between our drift measure and planning success, which the drift rule relies on.

**Encoder frozen, as intended.** Every reader and health value matches idm-s2: linear and kNN readers exactly, tree readers within 0.0002 (they vary slightly across machines).
