# I22 · Reality fitness: keep the directions where the planner's predictions come true

**Source:** Caleb's question (2026-12-19), following the use-it-or-lose-it thesis · **Targets:** "dream wrong" planning failures · **Lit verdict:** Partly done (same as [I16](I16-precision-planning.md)); no novelty claim · **Status:** stage 1 built (branch `i22/reality-fitness`); results pending

## The question

SUR keeps a slot of the note if changing it changes the prediction. This idea uses a stricter test: keep it if it makes the planner's predictions agree with what then really happens. Does picking slots that way make planning succeed more often?

Most planning failures at seed 0 are "dream wrong": the model predicted that its chosen plan would reach the goal, and it did not. The planner picks whichever action sequence looks best in imagination, so it also finds the sequences where the imagination is mistaken in its favour. [I16](I16-precision-planning.md) measures the imagination's error on recorded expert clips. The planner's own plans look quite different from expert actions, so the error there may be different too.

## How the test works

1. **Practise.** On practice episodes the model plans as usual, and each plan is run to its end in the simulator. We save the note at the start, the note the model imagined, and the note of the frame the camera really saw.
2. **Score each direction of the note:**

   skill = 1 − (imagined − real)² / (real − start)², each summed over all practice plans

   1 means the dream got the change exactly right. 0 means it did no better than saying "nothing will change". Below 0 it did worse than that.
3. **Plan the test episodes again**, ignoring the directions with no skill, and compare with ordinary planning on the same episodes.

No simulator state is used: the planner and the fit see only notes of camera frames.

A record also holds each plan's actions, so it can later be used to retrain the predictor, and simulator facts (cube pose, gripper position, opening and contact) for analysis only. The facts are named `label_*`, and the loader leaves them out unless `labels=True`, so `spectrum` and `fit` never see them.

## Conditions

The weights average 1 in every condition.

| name | what the goal cost does |
|---|---|
| `uniform` | ordinary planning, through the unmodified code path |
| `hard` | ignores each direction with skill ≤ 0 **in both halves** of the practice episodes. One that fails in only one half keeps its weight |
| `soft` | I16's precision weights, fitted on the planner's plans |
| `random` | ignores as many directions as `hard`, picked at random |
| `anti` | ignores as many as `hard`, the *most* skilful ones |
| `expert` | ignores directions with skill ≤ 0 on I16's expert clips. Its count can differ from `hard` |
| `expert_n` (optional) | as many as `hard`, the least skilful on expert clips |

Everything is done in two bases: the note's own 192 coordinates (`raw`) and the main directions of the dream error on expert clips (`pca`).

**Decision rule, fixed in advance.**
- **Yes:** `hard` or `soft` beats `uniform` on the paired sign test (p < 0.05) and beats `random`, and `anti` is worse than `uniform`. Then repeat on `idm-s1`, `idm-s2` and `none-s0` before claiming anything.
- **No:** `hard` and `soft` are level with `random`. The error is then spread over all directions, and the fix belongs in the predictor.

Two bases and two candidate conditions give four chances at p < 0.05, so one narrow win among the four is weak evidence. That is another reason for the repeat on other seeds.

## What must be said with any result

- **Stage 1 uses 400 practice episodes of simulator interaction that the baselines do not get.** It tests the hypothesis and is not a benchmark claim. The `expert` condition is the version that stays offline.
- **Pruning to reliable directions at planning time, on a frozen LeWM, is partly done in the literature** (Latent Projection 2610.26979; see I16's lit verdict). No novelty claim.

## Details that matter

- **Rows.** Practice is rows 200–599 of the 600-row list, test is rows 0–199 (seed 42, episode seeding). The two draws can land in the same recorded episode, so practice rows that share an episode with a test row are dropped, and `record` prints how many. `replan` refuses a fit that shares an episode with the test rows, or that comes from another checkpoint or recording.
- **Plans run to their end.** Ordinary evaluation stops an episode once the cube arrives, so the plans that worked would mostly be missing from the measurement. While recording, the environment's own `terminate_at_goal` switch is off. Each row gives two full plans. Plans made after the cube had already arrived are flagged, and the spectrum is shown with and without them.
- **Is the ranking real or noise?** The spectrum reports the rank correlation between two disjoint halves of the practice episodes. If the halves disagree, choosing directions by skill is choosing by luck.
- **Counts that make no sense to test.** `fit` prints how many directions are cut. If that is fewer than 5 or more than half, `replan` stops unless `--allow-odd-cut` is given.
- **One ruler for "was the dream wrong?"** Each condition plans with its own cost, so costs cannot be compared between conditions. The failure split (`end_plain/*`) is therefore computed in LeWM's plain cost for all of them.
- **Generation 2.** Practise again with the `hard` weights, refit and add the new cuts to the old ones. Stop there, or earlier if nothing new fails.

## Commands

Listed at the top of `scripts/diag/reality_fitness.py`: `record` → `spectrum` → `fit` → `replan`, then once more for generation 2. The expert comparison needs `scripts/precision_fit.py --run <run>`, with and without `--basis pca`, made with this branch's code or later.

## Results

None yet.
