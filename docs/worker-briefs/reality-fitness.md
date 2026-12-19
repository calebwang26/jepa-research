# Worker brief · I22 reality fitness (eval side)

**Owner:** eval chat (`p6/eval`). **Branch:** `i22/reality-fitness`, cut from `i16/precision` once PR #60's required fixes are in. **GPU cap for stage 1:** $8. **Reports to:** master agent chat, by message.

## The question (Caleb's, 2026-12-19)

SUR keeps a slot if it changes the prediction. The sharper fitness test: **keep a slot if it makes the planner's predictions agree with reality.** Does selecting slots by that test raise planning success?

Why we think it might: most failures are "dream wrong" (33 to 35 of 40 to 46 at seed 0): the model predicted the chosen plan reaches the goal and it did not. Searching harder finds cheaper plans with no more success. The planner's own plans are far from expert actions, and that is where the imagination is wrong.

## What exists already

- **I16 (`i16/precision`, PR #60):** measures the imagination's error per direction on **recorded expert clips** and down-weights unreliable directions in the planner's cost. Never run on a GPU. It is the offline control for this idea.
- **`run_planning(cost_dim_weights=…)` and `scripts/diag/cost_weights_eval.py`:** plan with a re-weighted cost, no retraining.
- **`plan/audit/*` and Diagnostic A:** already pair imagined notes with the notes of the real frames along executed plans.

## The one new thing

Measure each direction's fitness on **the planner's own executed plans**, not on expert clips: the model plans, the plan is run in the simulator, and the imagined note is compared with the encoder's note of the frame the camera then saw. No simulator state is used anywhere; the planner never sees ground truth.

## Stage 1 (no retraining). Build and run on `idm-s0` first.

**Split.** The 600-row episode list, episode seeding 42. Fit on rows 200 to 599 (dev). Report on rows 0 to 199 (test). The fit file lists its episodes and the eval refuses on any overlap, as I16 does. The fit is tied to the checkpoint it was made on.

**1. Record.** On the dev rows, plan with the standard cost. For every plan the planner commits to, at the horizon the cost is computed on, save: start note `z0`, imagined note `zhat`, real note `z` (encoder on the real frame after executing the plan's actions), goal note `zg`.

**2. Fitness per direction** `d`, in two bases (raw coordinates; I16's `--basis pca`):

  skill_d = 1 − Σ (zhat_d − z_d)² / Σ (z_d − z0_d)²

the share of the real change that the dream got right. `skill_d ≤ 0` means the dream is no better than assuming nothing changes. Report the sorted spectrum, the share of dream-error energy in the worst 10 / 25 / 50% of directions, and the rank correlation with I16's expert-clip error at k = 5. **Send this spectrum as soon as it exists; it is a result on its own.** A flat spectrum means slot selection cannot help.

**3. Select and re-plan on the test rows.** Mean weight stays 1 in every condition.
- `hard`: weight 0 where `skill_d ≤ 0`, 1 elsewhere. No tuned setting.
- `soft`: I16's precision weights, fitted on the planner's plans instead of expert clips.
- Control `random`: the same number of directions masked at random.
- Control `anti`: the same number masked, taking the fittest.
- Control `expert`: `hard` with skill measured on expert clips (I16 as built).

**4. One more generation.** Re-record the dev rows planning with the `hard` weights, refit, mask cumulatively, re-plan the test rows. Stop after generation 2, or earlier if no direction has `skill_d ≤ 0`.

**Report per condition:** all / must-move / turn-needed, turn pose15, paired won / lost against the uniform-cost base (which must reproduce the protocol score exactly on the same box), Diagnostic A's split, `plan/audit/expert_rank`.

**Decision rule, fixed in advance.**
- **Yes:** `hard` or `soft` beats uniform on the paired sign test (p < 0.05), beats `random`, and `anti` is worse than uniform. Then repeat on `idm-s1`, `idm-s2` and `none-s0` before anything is claimed.
- **No:** `hard` and `soft` are level with `random`. The error is spread over all directions; the fix belongs in the predictor, not in slot selection.

## What must be stated with any result

- Stage 1 uses 400 practice episodes of simulator interaction that the baselines do not get. It is a test of the hypothesis, not a benchmark claim. The `expert` control is the version that stays offline.
- Planning-time pruning to reliable directions on a frozen LeWM is partly done in the literature (see I16's lit verdict). No novelty claim.

## Order of work

Tonight's progress-block verdict first. Then PR #60's fixes (this builds on them), then this, then PR #59, then the rest of the 600 pass.

## Stage 2 (not approved; needs a budget decision)

Move the selection into training: practice, measure skill, retrain the predictor on the practice rollouts (a known technique), and re-seed the unfit directions with the evolution machinery using this fitness (the part specific to Caleb's thesis). Arms must separate the two, with a control that gets the same number of extra expert episodes.
