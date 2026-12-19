# Worker brief · I23 practice retraining (stage 2 of I22)

**Owners:** training side: Evo chat, branch `i23/practice-sleep` cut from main. Eval side: eval chat, on `p6/eval`. **GPU cap:** $15 for the single-seed test (raised from $12 on 2026-12-19 after the measured projection of $10 to $12.50). **Reports to:** master agent chat, by message. **Approved by Caleb:** 2026-12-19 (budget raised to $1,000, "spend efficiently").

## The question

On `idm-s0`'s own plans the dream is right about 64% of the real change; on expert moves about 98%. In 62 of 95 failed first plans the model imagines carrying a cube it never picked up, and closing the gripper 21 cm from the cube puts the imagined cube in the hand in 77% of frames. The training data has almost no example of a closed gripper away from the cube. **If the predictor is retrained on what really happened when its own plans were executed, do the dreams stop lying, and does planning improve?**

## What exists

- **Records** (`reality_fitness.PlanRecorder`, format 2, `scripts/diag/reality_fitness.py record`): per committed plan the start note `z0`, the imagined notes, the real notes at blocks 1..5, and the normalised actions per block. Feeding `z0` and the actions back through the model reproduces the imagined notes (tested). `label_*` arrays are simulator facts for analysis only.
- **`python -m jepa_research.sleep`**: retrains only the predictor, encoder and projector frozen and checked, and writes a run folder the eval scores unchanged. `sleep` mode learns from dreams on expert clips; `nap` is its control.
- **Controls on file:** `idm-s0-sleep` and `idm-s0-nap` (more predictor training on expert clips only; no planning change over three seeds).

## The one new thing: `sleep.mode=practice` (Evo chat)

Each batch is half expert clips (the existing `sleep` loss, unchanged) and half practice plans:

- From a record: start at `z0`, roll the plan's own actions for 5 blocks **with the function the planner uses** (the one the recorder's reproduction test uses), with gradients, and take the squared error against the real notes at every block.
- Config: `sleep.practice.records=[paths]`, `sleep.practice.share=0.5`, `sleep.practice.val_frac=0.2` (held out by episode), `sleep.practice.steps=4000`. Output folder `<run>-practice<k>`.
- Required tests: before any training the practice rollout equals the record's imagined notes; encoder and projector are bit-identical after training; a record from another encoder (fingerprint, as in `proposal.py`) or with format < 2 is refused; `label_*` is never loaded; the validation episodes never enter a training batch; `share=0` trains exactly as `sleep` does.
- Reads records only through `reality_fitness.load_record(path)` (never `labels=True`). Uses `z0`, the real notes, `actions`, `env`, `plan`, and the meta.

## Practice rows (eval chat)

- `record` gains `--practice-round K --practice-rows N`: start rows drawn like the protocol's but from their own generator per round, **never from an episode that holds any of the 600 protocol rows**, and disjoint between rounds. The record file lists its episodes; the eval refuses to score a model on an episode it practised on.
- `record --limit 4` on a box before any full recording (PR #84 and #87 were only checked with a tiny untrained model).

## The loop, on one box, `idm-s0` only

Round size 1,200 episodes (about 2,400 plans). M0 = `idm-s0`.

1. Record round 1 with M0. Train M1 from M0 on expert + round 1.
2. Record round 2 with M1 (new rows). Train M2 from M1 on expert + rounds 1 and 2.
3. Record round 3 with M2. Train M3 from M2 on expert + rounds 1 to 3.

No setting is chosen on the 200 test rows. If a choice is unavoidable, make it on held-out practice error or on the 400 dev rows and say so.

**Report after each round** (A10G, same card as the baseline):
- Skill of the model that just practised, on its fresh record: pooled skill at the horizon, and the share of plans whose dream arrives while reality does not. M0's figures: pooled skill 0.63 (0.58 to 0.68), and **86 of 394** first plans (21.8%) are false arrivals. (Corrected 2026-12-19 from "105 of 394", an uncorrected count of first plans that did not arrive, which never tested whether the dream arrived. Definition, fixed before any practised model existed: a dream arrives if its last imagined note is at least as close to the goal note as the 90th percentile of the real last notes of must-move first plans that arrived, 40.4 for M0; M1 to M3 use M0's cut-off because the encoder is frozen. By group, must-move first plans: no contact, no turn 56 of 81; contact, turn 14 of 51; contact, no turn 10 of 86; no contact, turn 6 of 13. Script: `scripts/diag/practice_skill.py`.)
- Planning on the 200 test rows: all / must-move / turn-needed and the four contact-by-turn rows, won / lost against M0 (75.5 / 60.8 / 52.1; no contact at start 25.6) and against the control.
- Drift on expert clips at 10 steps (position, yaw) against M0 and the IDM seed range.
- The gripper probe (close in place, 200 frames): share with the imagined cube in the hand. M0: 77%.

**Control:** a model trained with `share=0` for the same total steps (if `idm-s0-sleep` does not match the steps, train the matched one). It separates "practice data" from "more predictor training".

## Decision rule, fixed in advance

- **Yes:** M3 beats M0 on the paired sign test over the 200 test rows (p < 0.05), beats the control, and expert-clip drift is not outside the IDM seed range. Then `idm-s1`, `idm-s2` and one plain seed before anything is claimed.
- **Mechanism only:** the no-contact rows improve (n = 43, paired) or the gripper probe falls, but the total does not. Reported as such.
- **No:** level with the control. Report the skill curve over rounds, which says whether the dreams did not improve or improved without helping.

## What must be stated with any result

- Practice is simulator interaction the baselines do not get (3,600 episodes here). This tests a hypothesis; it is not a benchmark claim against offline methods.
- Learning a model from its own rollouts is a known technique. No novelty claim.
- One seed.

## Order of work

Evo chat: build, tests, PR to the master agent. Eval chat: the `--limit 4` smoke and the practice-row option now; round 1 recording as soon as a box is free (it does not need the new training code); retraining starts when the training PR is merged. The eval chat runs the whole loop on its box, including the retraining steps, and keeps to one box.
