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

- **Same-card rule (2026-12-19)**: the planner's score depends slightly on the graphics card. The same model on the same 200 episodes usually changes the outcome of 5 to 8 of them when the card changes (none-s2 13, none-ddrift-s0 18): idm-s0 went from 77.0% (g6e) to 75.5% (A10G), idm-s1 from 78.0% (g6e) to 77.0% (A10G), idm-ddrift-s0 from 83.0% (L4) to 83.5% (A10G). So a verdict only compares runs scored on the same card, and a gap of a few episodes between cards means nothing. Scores from before per-episode random seeds (2026-12-18) differ more: idm-s2's old score changed on 23 episodes when rescored (79.5% to 75.0%), which mixes a new card with new planner seeds.
- **† marks a planning score from before per-episode random seeds**, here and in `eval/summary.md`. Don't compare a † number with one without it. The final table will use only scores without †.

## First result: plain SIGReg vs SIGReg + IDM (3 seeds each, scored 2026-12-18)

The two baselines SUR must beat. Mean ± 95% CI over seeds 0–2.

| | plain | + IDM |
|---|---|---|
| plans: all episodes † | 64.7 ± 8.0% | 78.5 ± 6.6% |
| plans: cube must move † | 43.5 ± 12.8% | 65.6 ± 10.5% |
| plans: cube must also turn † | 25.0 ± 9.0% | 61.1 ± 15.8% |
| ...and ends up facing the right way (±15°) † | 18.1 ± 3.0% | 53.5 ± 15.8% |
| final yaw error on turn episodes (median; doing nothing = 13.6°) † | 14.2° | 6.1° |
| cube yaw readable from the notes (R², linear) | −0.14 | 0.65 |
| imagination drift after 10 steps (`pos_self_cm`) | 1.47 ± 0.33 cm | 2.43 ± 0.52 cm |
| how precisely position can be read (`reader`) | 2.43 cm | 1.06 cm |
| imagined cube position vs truth after 10 steps (`pos_cm`) | 2.46 cm | 2.52 cm |

Rescored with per-episode seeds, all six models on the same card (A10G), the planning rows say the same thing:

| | plain | + IDM |
|---|---|---|
| all episodes | 66.0 ± 4.5% | 75.8 ± 2.6% |
| cube must move | 45.6 ± 7.2% | 61.3 ± 4.1% |
| cube must also turn | 24.3 ± 6.0% | 56.2 ± 9.0% |

In plain words:
- **Plain SIGReg cannot turn the cube.** Its notes barely record which way the cube faces (R² below 0), so the planner can't tell a turned cube from an unturned one. On turn episodes it ends no closer in angle than doing nothing.
- **IDM fixes that.** IDM is the extra job of guessing the action from two frames. Turning the cube needs particular actions, so the notes are pushed to record the cube's angle. Turn success goes from 25% to 61% (†), and the gain holds on every seed.
- **The price is drift.** IDM's imagination wanders about 1 cm more over 10 steps. But its notes pin position down more than twice as precisely, so the imagined cube ends up equally far from the truth either way.
- **The bar for SUR**, by the drift rule: plan at least as well as +IDM without drifting more than it (`pos_self_cm` k10 ≈ 2.4 cm).

## Notes for the write-up

- idm-sur-s0 reads position far better than sigreg-none-s0 (reader floor 1.10 vs 2.51 cm) but its imagination drifts more (2.73 vs 1.58 cm), so the two end up about equal against the truth (2.73 vs 2.55 cm), while it plans much better (73% vs 66%, both †). Plain IDM shows the same pattern on all 3 seeds (table above), so it comes from IDM, not SUR.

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

**Direct measurement of the exploitation: 3 seeds, all 200 episodes (replaces a 60-episode first look that overstated the effect).**

**What we measured.** The planner's first plan runs whole for 25 steps before it re-plans. After its first 5-step block, we compare:
- the note the model *dreamed* for that moment;
- the note of the frame the simulator *really* produced.

Distances are in units of the model's own one-step error, so arms with different note scales are comparable. Only episodes still running at that point count. Mean ± 95% CI over seeds 0–2:

| | IDM | plain SIGReg |
|---|---|---|
| dream-vs-reality after one block, successes | 4.4x ± 0.4 | 7.4x ± 3.5 |
| the same, failures | 10.3x ± 6.4 | 15.3x ± 0.6 |
| failures ÷ successes, per seed | 1.9, 2.2, 2.9 | 1.9, 2.6, 1.9 |
| expert's plan beats CEM's on the model's own cost | 16% ± 5% | 47% ± 3% |
| how unusual CEM's actions are: Mahalanobis distance per 5-step block, failures / successes (the expert's: 4.2) | 10.3 / 9.9 | 12.4 / 10.7 |
| share of CEM blocks more unusual than 99% of recorded blocks, failures / successes | 14% / 5% | 29% / 14% |

**What it shows.**
- **Failures leave the dream about twice as fast as successes,** in all six runs (ratio at least 1.86). That is a moderate but consistent effect.
- **Every CEM plan is unusual:** about 10 against 4.2 for the expert's recorded actions. Failures are only the more extreme end. So "the planner exploits model error" is real, but it isn't the whole story of why plans fail.
- **On plain SIGReg the expert's plan out-scores CEM's in about half the episodes;** on IDM in only 16%. So with plain SIGReg, CEM often fails even to find the plan its own model prefers. That is a search failure as well as a model failure.
- **A steadier dream is not harder to fool.** idm-slow-s0, whose dream drifts less, has the same failure gap as idm-s0 (7.8x vs 7.9x).

**Model failure, not search failure (plain SIGReg).** For each failed episode we compared, on the model's own cost, the plan the planner settled on with the expert's recorded plan.
- On IDM, the planner's plan usually scores better than the expert's, and still fails: a plain model failure (65% of IDM's failures).
- On plain SIGReg, the expert's plan scored better in about two-thirds of failures. That first looked like the planner not searching enough.
- The budget check below rules that out. With twice the search rounds, the planner finds plans the model scores better than the expert's in 74% of episodes, and success doesn't move.
- **So plain SIGReg's cost has wrong plans as cheap as right ones.** Those failures are the model's, not the search's.

**Budget check on plain SIGReg (none-s0): mostly not a search-budget problem.** Same 200 episodes and planner seed, compared episode by episode (`results/phase3/eval/diag/budget_none_s0/`):

| planner budget | success all / must-move / turn | vs default (won/lost) | median plan cost | expert's plan scores better |
|---|---|---|---|---|
| default (300 samples × 30 rounds) | 64.0 / 42.4 / 22.9 | – | 1.74 | 52% |
| 2× samples | 68.0 / 48.8 / 27.1 | +14 / −6 (p = 0.12) | 2.08 | 59% |
| 4× samples | 68.0 / 48.8 / 27.1 | +13 / −5 (p = 0.10) | 2.63 | 60% |
| 2× rounds | 64.5 / 43.2 / 20.8 | +5 / −4 (p = 1.0) | 0.80 | 26% |
| *oracle: search starts at the expert's plan (not a score)* | *97.5 / 96.0 / 97.9* | *+67 / −0* | *0.74* | *7.5%* |

- **More rounds find much cheaper plans, but success doesn't move.**
  - The planner now beats the expert's plan on the model's own cost in most episodes, and still fails.
  - 37 of the 71 failures are plans the model scores *better* than the expert's.
  - So most "candidate search failures" were plans the planner hadn't yet pushed into a wrong low-cost spot. Search harder and they become model failures.
  - For plain SIGReg the label is misleading: its cost landscape has wrong plans that score as well as the right one.
- **Started at the expert's plan, the same planner and model succeed 97.5% of the time.**
  - The plan it ends with isn't the expert's: its cost falls to 40% of the expert's, and its actions move far from the expert's.
  - So the right answer sits in a good valley of the model's cost landscape, and the planner stays there once inside. From a blind start it usually settles in a different, equally deep valley that fails.
  - (Not a score: it uses the recorded answer. The planner returns the average of its best samples, so its final plan isn't guaranteed to cost less than the expert's.)
- **Implication:** plain SIGReg's planning gap to IDM is mostly *which valley the planner lands in*, not too little search. The same check on idm-s0 is running.

*Footnote:* 2× or 4× samples add about 4 points (+14/−6 and +13/−5 episodes, p ≈ 0.1). That's suggestive, not significant, and it stops growing after 2×. The rescoring pass keeps LeWM's default budget (300 samples × 30 rounds) so results stay comparable with LeWM's protocol.

**Replay noise.** Re-planning the same checkpoint on the same 200 episodes moved success by +2, 0 and −2 points (IDM) and −0.5, +0.5 and +5 points (plain). The cause: the planner (CEM) draws random numbers, and which numbers an episode got depended on which other episodes shared its batch.

**Fix: per-episode seeding** (`--plan-seeding episode`). Each episode's random numbers now come from the episode itself, so a rerun is exactly reproducible. Checked on idm-s0: batch 25 vs batch 10 gave identical success on all 50 shared episodes.

**What's left is genuine planner luck** (`results/phase3/eval/diag/replay_noise_idm_s0.json`):
- With three different planner seeds (42, 43, 44), idm-s0 scored 77.0%, 76.5% and 75.0%. That's a standard deviation of 1 point.
- 34 of the 200 episodes are knife-edge: they succeed with some seeds and fail with others.
- So a single planning score still carries about ±2–3 points of luck. Planning differences smaller than that, between two single-seed runs, are noise.

**Knife-edge vs always-fail (idm-s0, three planner seeds).**

| | episodes | dream-vs-reality gap after one block (median) | expert's plan scores better than CEM's |
|---|---|---|---|
| always succeed | 133 | 4.4 | 8% |
| knife-edge (flip between seeds) | 34 | 4.9 | 29% |
| always fail | 33 | 10.7 | 39% |

- Knife-edge episodes look like successes to the model: its dream stays about as accurate. Whether they succeed is down to the planner's luck.
- The 33 always-fail episodes are the ones that say something about the model: there the planner's plan leaves the dream about 2.4x faster.
- The gap column comes from the audit run, a single planner draw, in the model's raw note units.

**Three sources of planning noise, and what each fix does.**

1. **Planner luck:** about 1 point (SD) on idm-s0. Removed between reruns by episode seeding; averaging several planner seeds would shrink it further.
2. **Which episodes we test on:** about 2.9 points (standard error at 78% success over 200 episodes).
   - When two models are compared on the same 200 episodes, only the episodes where they disagree count: about 2 points at 200 episodes, about 1.2 at 600.
   - So the rescoring pass plans **600 episodes** (one planner seed) for the baselines and key arms.
   - The first 200 are exactly today's episodes, so every earlier table stays a subset and comparable (`plan/first200/*`).
   - Turn-needed episodes triple, from 48 to about 144.
3. **Which training seed we got:** IDM 75.5 / 80.5 / 79.5, SD 2.6 points.
   - This one dominates the headline ± over three training seeds (the 95% multiplier is 4.3 when n = 3).
   - **More planning episodes will not shrink the headline interval much; only more training seeds do.**

**Protocol fact: most planning episodes come from recordings the model trained on.**
- Following LeWM's evaluation, the planner draws start/goal pairs from the whole recording.
- Only 1,000 of the 10,000 recorded episodes are held out from training, so about 90% of planning episodes start in one the model saw.
- That's the same for every arm, so comparisons between arms stand.
- From the rescoring pass on, scores are also split into `plan/heldout/*` (start in a held-out episode, about 60 of 600) and `plan/train_ep/*`.


These numbers are now computed for every scored run (`plan/audit/*` in metrics.json, five of them in summary.md):
- `plan/audit/expert_rank`: the share of episodes where the expert's plan beats CEM's on the model's own cost. Higher means the model ranks the true plan better.
- `plan/audit/gap_k1_over_onestep_failure`: how far reality leaves the dream after the first block on failed episodes.

## What fools the model (idm-s0, 2026-12-19)

This goes a step further than the "no contact" diagnosis above. One trained model (idm-s0), so treat it as a strong lead, not a general result.

**How we looked.** The planner made 788 plans on 394 practice episodes, and every plan ran to its end. Simple readers then turned the model's imagined notes, and the notes of the real frames, into cube and hand positions. On failed episodes the readers' cube-to-goal distance is typically 1.1 cm off the simulator's (one in ten is off by 6 cm or more).

**1. The error sits in particular plans, not in particular parts of the note.**
- We asked whether some of the note's 192 numbers are so unreliable that the planner should ignore them. None is: each predicts better than assuming nothing changes.
- A quarter of the plans hold 75% of the error. So switching off parts of the note has nothing to switch off, and that test was stopped.

**2. In most failed first plans, the hand goes where the model expects and the cube doesn't.** 95 of 394 first plans fail. 62 of them start without touching the cube:

| median, at the end of the plan | imagined | real |
|---|---|---|
| hand to goal | 1.4 cm | 1.9 cm |
| cube to goal | 1.5 cm | 15.2 cm |

The other 33 start in contact, and there the hand itself is usually imagined wrongly too. A second plan rescues only 4 of the 95.

**3. Closing the hand is enough to fool it.** We gave the model 200 scenes with an open hand far from the cube (about 21 cm) and made it imagine simple moves. In reality the cube would stay put in all of them.

| move | imagined cube ends in the hand |
|---|---|
| stay, hand open | 0% |
| stay, close the hand | 77% |
| move away, hand open | 0% |
| move away, closing the hand | 64% |

- A likely reason: in the expert recordings a closed hand almost always holds the cube. Only 183 of about 909,000 closed-hand frames have the hand more than 5 cm from it.
- *Not settled:* the cube reader learned from the same recordings and may share part of this shortcut. And we haven't yet seen that the planner's failed plans close the hand too early, because that recording didn't save the actions. The next one will.

**4. The model can't warn us.** Before acting, no signal we tried flags the bad plans well: how unusual the actions are, the predicted cost, or how far the imagination travels (AUC 0.42 to 0.60 on must-move episodes, where 0.5 is a coin flip).

**What it points to:** letting the predictor learn from its own practice attempts, including closing the hand on nothing. The practice episodes used here are extra data the baselines don't get, so any result built on them must say so.

Scripts: `scripts/diag/i22_*.py`. Numbers: `eval/diag/i22_idm_s0/`.

## Practice: learning from its own attempts (I23, 2026-12-19)

**The idea.** The expert never closes the hand on nothing, so the model never saw that go wrong. Let the model attempt 1,200 episodes in the simulator (2,400 plans), record what really happened, and retrain only its predictor, half on those recordings and half on the expert clips. This is a known technique. It also uses simulator time the baselines don't get, so every practised model is compared with **its own control**: the same retraining on expert clips only.

**What practice clearly does: it removes the empty-hand mistake.** Close the hand at least 10 cm from the cube, and ask how often the model imagines ending up holding it:

| | before | control (same retraining, no practice) | after practice |
|---|---|---|---|
| idm-s0 / s1 / s2 | 77 / 53 / 74% | 70 / 45 / 75% | 0 / 0 / 0% |

**What the original form does to planning: ahead on every seed, not established.** (The repaired form below is confirmed.) 200 episodes, A10G:

| | practised (s0 / s1 / s2) | control | difference per seed | seeds 1 and 2, won / lost |
|---|---|---|---|---|
| all episodes | 83.0 / 83.5 / 84.0% | 75.0 / 79.5 / 80.0% | 5.3 ± 5.7 | +34 / −18 (p 0.04) |

- The rule needed both parts: seeds 1 and 2 ahead with p < 0.05 (met), and an average over three seeds clearly above zero (not met). So it is **open**.
- The lead sits where the hand starts away from the cube (+26 / −6 on seeds 1 and 2).

**The side effect, and a repair.** After practice the model often fails to imagine *real* grasps: with the hand closing right at the cube, it holds on in 39 / 50 / 55% of the cases the simulator says it should (control 96 to 97%). Cause: the practice plans start from one real note and the expert clips from three, so the model could tell the two apart by their form and learned "one note means the grasp fails". The repair gives some (0.5) or all (1.0) of the expert clips the one-note form too.

| idm-s0 | practised | its own control | won / lost | real grasps imagined | empty-hand mistake |
|---|---|---|---|---|---|
| original form | 83.0% | 75.0% | +21 / −5 | 39% | 0% |
| repaired, 0.5 | 82.0% | 78.5% | +15 / −8 (p 0.21) | 82% | 0% |
| repaired, 1.0 | 81.0% | 77.5% | +16 / −9 (p 0.23) | 84% | 0% |

- The repair removes most of the side effect and keeps the empty-hand fix. Its planning lead over its own control is 3.5 points and **misses the mark we set** (p < 0.05 on this seed).
- That mark was too strict for one seed: it was set from seed 0's 8-point lead, the largest of the three. After seeing the 0.5 result, and before the 1.0 control was scored, the rule for *going on* was changed: 0.5 goes on to idm-s1 and idm-s2 anyway. The verdict above was not changed.
- The original form stopped after two rounds instead of the planned three ("not evaluated at round 3"): round 2 added nothing (81.5%), and real grasps fell to 8%.

**Do its own plans matter, or would random movements do?** Not established. By the fixed rule (each model at the step its own held-out practice error picks) own plans are ahead of random on all three seeds: 83.0 / 83.5 / 84.0% against 80.5 / 80.5 / 82.5% (seeds 1 and 2: +22 / −13, p 0.18; 2.3 ± 1.9 per seed, an interval that is narrower than 200 episodes can really support). Random practice also removes the empty-hand mistake (0 to 1% on all three seeds), and loosens the grip less than the original form did (real grasps imagined: 78 / 85 / 85% against 39 / 50 / 55%). **The lead depends on the training step.** The random runs were picked at step 3,500 and the own-plan runs at 4,000. With both at 4,000, as we had said we would also report, random scores 80.0 / 82.0 / 84.0%: the lead is 3.0 / 1.5 / 0.0 points (seeds 1 and 2: +15 / −12, p 0.70). All seeds practised the same random movements, so this is one draw.

### The repaired form on three seeds: confirmed

| 200 test episodes, A10G | practised (s0 / s1 / s2) | its own control | difference per seed | won / lost |
|---|---|---|---|---|
| all episodes | 82.0 / 85.0 / 84.0% | 78.5 / 79.5 / 79.0% | 4.7 ± 2.6 | seeds 1 and 2: +34 / −13 (p 0.003) |
| hand starts away from the cube | | | | three seeds: +32 / −9 |
| hand on the cube, turn needed | | | | three seeds: +4 / −10 (p 0.18) |

- Both parts of the rule are met: seeds 1 and 2 ahead with p < 0.05, and the three-seed average clearly above zero. Against the IDM models before any retraining the gain is 7.8 ± 3.1 points (+62 / −15).
- **Where the hand already touches the cube and must turn it, practice is behind on every seed here.** It was named in advance as the thing to check on other episodes, and it did not repeat there (see "Does practice hold on other episodes?").

| | before | control | after practice |
|---|---|---|---|
| empty-hand mistake, s0 / s1 / s2 | 77 / 53 / 74% | 72 / 48 / 79% | 0 / 1 / 0% |
| real grasps imagined (from one note) | 95 / 97 / 97% | 99 / 98 / 98% | 82 / 91 / 87% |
| cube position, error after 10 imagined steps | 2.53 / 2.19 / 2.57 cm | 1.42 / 1.34 / 1.37 cm | 1.79 / 1.66 / 1.74 cm |
| cube rotation, the same | 9.0 / 7.1 / 10.5° | 4.4 / 3.6 / 4.7° | 5.0 / 4.1 / 5.3° |

- Imagination on the expert's movements is better than before practice on every seed, and slightly behind the control on every seed. So practice does not break the drift rule.
- The repair works as intended: real grasps are imagined about equally well from one, two or three notes (s1: 91 / 93 / 92%; the original form: 50 / 53 / 93%).
- **What this does not show.** Practice uses 1,200 simulator episodes the baselines never get. It is a known technique. The model's *own* plans were not shown to matter (above). Seed 0's score was known before the rule for the other two was written.

### Practice on the square-trained IDM models: confirmed

| 200 test episodes, A10G | practised (s0 / s1 / s2) | its own control | difference per seed | won / lost |
|---|---|---|---|---|
| all episodes | 90.0 / 89.0 / 90.0% | 82.0 / 83.0 / 82.0% | 7.3 ± 2.9 | seeds 1 and 2: +40 / −12 (p 0.0001) |
| hand starts away from the cube | | | | three seeds: +45 / −4 |
| hand on the cube, turn needed | | | | three seeds: +6 / −6 |

| mean of three seeds | before | control | practised |
|---|---|---|---|
| IDM | 75.8% | 79.0% | 83.7% |
| IDM + square | 82.7% | 82.3% | 89.7% |

| IDM + square, s0 / s1 / s2 | before | control | after practice |
|---|---|---|---|
| empty-hand mistake | 69 / 66 / 47% | 71 / 64 / 52% | 0 / 0 / 0% |
| real grasps imagined (from one note) | 99 / 98 / 98% | 99 / 100 / 99% | 92 / 94 / 95% |
| cube rotation, error after 10 imagined steps | 14.2 / 14.4 / 17.4° | 6.6 / 7.4 / 8.9° | 8.3 / 8.2 / 10.5° |
| cube position, the same | 2.58 / 2.59 / 2.50 cm | 1.21 / 1.25 / 1.25 cm | 1.60 / 1.64 / 1.67 cm |

- **No practised model imagines worse than the worst plain IDM seed** (10.5°, 2.57 cm), so the drift rule is not broken. Seed 2 sits at the limit for rotation.
- **The rotation repair comes from the retraining on clean expert clips, not from practice:** the controls have the lowest error on every seed. The IDM controls improve too (3.6 to 4.7°), so with equal retraining the square still costs rotation.
- The retraining alone does not help these models plan on the 200 test episodes (82.3% against 82.7% before). On the 394 other episodes it does (83.8% against 80.6%).
- **Not like for like with plain IDM:** practice adds 1,200 simulator episodes and 4,000 training steps. The fair comparison is the one with the control.

### Does practice hold on other episodes? Yes, for both

394 episodes that share nothing with the 200 test episodes or the practice episodes. The rule was committed before any of these scores (`pass_mark.py --practice repaired51 --dev`): three seeds together with p < 0.05, and every seed ahead.

| 394 other episodes | practised (s0 / s1 / s2) | its own control | won / lost | gain | gain on the 200 test episodes |
|---|---|---|---|---|---|
| IDM | 82.5 / 85.5 / 83.0% | 77.9 / 81.7 / 78.7% | +84 / −34 (p 0.000005) | 4.2 ± 1.8: **held** | 4.7 |
| IDM + square | 90.6 / 88.3 / 86.3% | 83.2 / 84.3 / 83.8% | +89 / −34 (p 0.0000007) | 4.7 ± 1.8: **held** | 7.3 |

- **About 4 to 5 points is the honest size.** Always quote the 7.3 beside the 4.7.
- The gain again sits where the hand starts away from the cube: +53 / −20 and +72 / −17.
- Hand on the cube and a turn needed, test and other episodes together: IDM +15 / −19 (p 0.61, not significant), IDM + square +16 / −15. No cost shown.
- **Everything together** (square, retraining and practice) against plain IDM on these episodes: 88.4% against 77.8%, 10.6 ± 2.1 points. Not like for like: practice uses simulator episodes that plain IDM never gets.
- One footnote: the empty-hand mistake was first noticed on these episodes, with idm-s0. They played no part in choosing the models, but seeds 1 and 2 are the cleaner evidence.

**On their own plans, practised models imagine the cube's position better** (first plans, mean error, unpractised / control / practised): IDM 5.9 / 5.2 / 4.5 cm, IDM + square 5.2 / 4.3 / 3.4 cm, lower than the control in all six pairs. The typical (median) plan does not change against the control; the bad misses get smaller or rarer. Rotation does not improve against the control. Descriptive only: each model is measured on its own plans, and practised plans move the cube further.

**Without IDM (none-s0, one seed, no verdict):** 67.0% against 65.5% for its control (+17 / −14). It gains where the hand starts away from the cube (+9 / −2) and loses about as much elsewhere. Real grasps fall from 85% to 70%, and position error after 10 steps rises from 1.58 to 1.85 cm (control 1.48).

## What imitation already solves (I21)

Goal-conditioned imitation from SIGReg notes solves the position task at ceiling on held-out episodes, and even from a random frozen encoder it reaches 84.5%. So blind-CEM scores measure how well CEM on the model's cost recovers what imitation already has, and the note's quality shows in orientation (turn pose15: random 23, plain 43–57 over three seeds, IDM 87–93 over three seeds).

The square-trained IDM model (next section) scores 93 on clean frames, inside the IDM range: this test finds no extra turn information in its note.

The two models trained with the progress signal score 93 (idm-prog-s0) and 90 (idm-slow-prog-s0), one seed each, also inside the IDM range.

Numbers: `eval/diag/i21_*/`.

## Training with a coloured square: three seeds and two controls (2026-12-19)

**In one line:** with IDM, the square makes planning better on all three seeds and imagined rotation worse on all three. Under the project's drift rule that is **not a win**; whether the trade is worth having is Caleb's decision. The first look (seed 0 only) is the next section.

**Planning on clean scenes (A10G, 200 episodes, no square in view).** Seeds 1 and 2 decide, because seed 0 is why we trained them. The rule was fixed before they were scored.

| | IDM + square (s0 / s1 / s2) | IDM | difference per seed | seeds 1 and 2, won / lost |
|---|---|---|---|---|
| all episodes | 83.5 / 81.0 / 83.5% | 75.5 / 77.0 / 75.0% | 6.8 ± 6.1 | +32 / −7 (p 0.00007): **confirmed** |
| right place and within 15° of the goal's angle, turn episodes † | 72.9 / 75.0 / 75.0% | 47.9 / 52.1 / 56.2% | 22.2 ± 7.9 | all three seeds +38 / −6 |

† Chosen after seeing the scores. It is here because "success" only checks where the cube ends up, never its angle, also on the episodes we call "must turn".

**The price (imagined cube after 10 steps, clean frames):**

| | IDM + square (s0 / s1 / s2) | IDM |
|---|---|---|
| rotation error | 14.2 / 14.4 / 17.4° | 9.0 / 7.1 / 10.5° |
| position error | 2.58 / 2.59 / 2.50 cm | 2.53 / 2.19 / 2.58 cm |

- Rotation is worse on every seed, however we measure it: two readers, starting from 1 or 3 real frames, after 5 or 10 steps, against the reader or against the simulator's truth.
- These are the expert's movements. **On the models' own first plans (394 other episodes) position is better and rotation worse, on all three seeds.** Imagined end against the simulator's truth: position 5.34 / 4.76 / 5.56 cm against 6.13 / 5.50 / 6.17 cm (−0.71 ± 0.23 per seed), rotation 11.0 / 11.6 / 13.1° against 10.4 / 9.4 / 10.1°. The rule was fixed before the recordings. These averages are pulled up by the third of plans that miss badly; the typical IDM plan is off by 2.8 cm.

**On those 394 other episodes the planning gain is smaller:** 80.2 / 81.7 / 79.9% against 77.4 / 79.2 / 76.9%, 2.8 ± 1.8 points (+77 / −44, p 0.003). Always quote it beside the 6.8. Over all 1,782 paired episodes the gain is 4.2 points. It sits in the same place: hand on the cube and a turn needed, +36 / −12.

**Without IDM: not a win.** Planning on the turn episodes rises (50.0 / 60.4 / 47.9% against 27.1 / 22.9 / 22.9%; confirmed on seeds 1 and 2, +34 / −4), all episodes together do not show a gain (6.2 ± 6.3), and position drift is worse on every seed (8.81 / 6.70 / 4.95 cm against at most 1.58). Closed.

**What makes it work? Two controls, one seed each, identical except for how the square behaves:**

| seed 0 | no square | flickers (new colour and place every frame) | fixed (one colour, never moves) | drifts (one colour, wanders) |
|---|---|---|---|---|
| plans: all episodes | 75.5% | 73.5% | 82.0% | 83.5% |
| plans: cube must also turn | 52.1% | 52.1% | 75.0% | 77.1% |
| how much of the note the square's colour moves | 0.06 | 0.00 | 0.42 | 0.34 |
| rotation error after 10 steps | 9.0° | 9.0° | 17.1° | 14.2° |
| directions the note uses (effective rank) | 76 | 77 | 52 | 56 |

- **A square that stays the same for the whole episode is enough. It does not have to move.** Fixed beats no square (+18 / −5, p 0.01) and is level with drifting (+4 / −7). Flickering gives nothing (+6 / −10).
- The gain and the price come together: both lasting squares have both, the flickering one has neither. That is a pattern over four models, not a proven cause.
- The flickering model learned to ignore the square: it stores none of its colour.

**When a square is in view while planning,** only a *different* square in the goal picture hurts much. No square / same square in the goal / different square: 83.5 / 83.5 / 58.0%, 81.0 / 81.0 / 60.0% and 83.5 / 80.0 / 58.5% for seeds 0, 1 and 2 (all on the A10G except seed 0's 58.0%, scored on an L4). The model stores the square's colour, so a goal with another colour asks for something no action can do.

**Stopped (2026-12-19):** Caleb ended the work on the square. The planned five-seed check was cancelled before seeds 3 and 4 were scored, so the result is "not evaluated at five seeds, by decision". The three-seed verdict and the figure on the 394 other episodes stand.

## Training with a drifting coloured square: the first look (seed 0, 2026-12-19)

**The idea.** Paint a coloured square at the bottom of every training frame. It keeps one colour per episode and wanders around, and no action affects it. The hope was that the model learns to spend its notes on what its actions can change.

**Clean scenes, no square in view (idm-ddrift-s0 vs idm-s0, both on the A10G, 200 episodes):**

| episodes | n | trained with the square | standard IDM | won / lost | p |
|---|---|---|---|---|---|
| all | 200 | 83.5% | 75.5% | +20 / −4 | 0.0015 |
| cube must move | 125 | 73.6% | 60.8% | +20 / −4 | 0.0015 |
| cube must also turn | 48 | 77.1% | 52.1% | +13 / −1 | 0.0018 |
| ...hand touches the cube at the start | 32 | 87.5% | 56.2% | +10 / −0 | 0.002 |
| ...hand does not touch it | 16 | 56.2% | 43.8% | +3 / −1 | 0.63 |

- The clearest gain is in turning a cube the hand already touches.
- The lead holds against all three standard IDM seeds on this card, whose mean is 75.8 ± 2.6% (all), 61.3 ± 4.1% (must move) and 56.2 ± 9.0% (must turn): +20 / −4 against idm-s0, +16 / −3 against idm-s1 (77.0%), +21 / −4 against idm-s2 (75.0%).
- **This was one training seed of the square-trained model, so it was a lead, not a result.** The p-values cover luck in the episodes, not luck in that model's training. Seeds 1 and 2 are in the section above.
- **Without IDM the square gives no overall gain.** none-ddrift-s0 on the same card: 69.0 / 50.4 / 50.0% (all / must move / must turn) against 65.5 / 44.8 / 27.1, 68.0 / 48.8 / 22.9 and 64.5 / 43.2 / 22.9% for the three plain models. It wins turn episodes against each (+14 / −3, +17 / −4, +17 / −4) and loses a few where the hand touches the cube and no turn is needed (+8 / −12, +6 / −14, +8 / −12).

**Scenes with a square in view (idm-ddrift-s0):**

| | all | cube must move | cube must also turn | card |
|---|---|---|---|---|
| no square | 83.5% | 73.6% | 77.1% | A10G |
| square in view, same square in the goal | 83.5% | 73.6% | 77.1% | A10G |
| square in view, a different square in the goal | 58.0% | 32.8% | 27.1% | L4 |

- A square in view does not hurt this model's planning. (The first two rows match by coincidence: 12 episodes differ, 6 each way.)
- The third row measures a goal the robot cannot reach: the goal picture asks for a square of another colour, and no action can change the square. The planner compares whole notes, the notes keep the square's colour, and that gap swamps the part about the cube.
- **On 394 other episodes the lead is smaller, and sits in the same place.** These are the held-out rows recorded for the dream study, not the 200 test rows: 80.2% against 76.9% for idm-s0 (+27 / −14, p 0.06), turn episodes 71.9% against 57.8% (+12 / −3, p 0.035), and "hand touches the cube, turn needed" 76.5% against 58.8% (+11 / −2, p 0.02). That last group is where we had predicted the gain. Still one training seed, and the two models ran on different cards (idm-s0 L4, the other A10G).
- **Its dreams are not clearly more faithful.** On its own plans the skill at the end of a plan is 0.63 for both models, and the dream wrongly arrives in 84 of 394 first plans against 86. Where it wins (touching, turn needed) its skill is 0.82 (0.73 to 0.89) against 0.74 (0.65 to 0.82), so the intervals overlap. Numbers: `eval/diag/i22_idm_ddrift_s0/`.
- **A square in view does not reliably hurt a standard IDM model, so we cannot say the training protects against it.** The pass mark was fixed before seeds 1 and 2 were scored: the three standard models had to lose 20 or more episodes net between them, and they lost 17. The answer by that rule is no, whatever the square-trained seeds do.

| standard model | no square | same square in view and goal | won / lost | net | p |
|---|---|---|---|---|---|
| idm-s0 | 75.5% | 70.0% | +4 / −15 | −11 | 0.02 |
| idm-s1 | 77.0% | 74.5% | +7 / −12 | −5 | 0.36 |
| idm-s2 | 75.0% | 74.5% | +8 / −9 | −1 | 1.0 |
| pooled | | | +19 / −36 | −17 | 0.03 |

  - The average cost over the three training seeds is 2.8 ± 6.3 points, which includes zero. The pooled p of 0.03 treats the same 200 episodes as fresh for each model, so it says nothing about luck between training seeds, and the seeds disagree (−11, −5, −1).
  - The first version of this section, written on seed 0 alone, said the training is what protects the model. Two more seeds did not bear that out.
  - The other half of the rule was that the three square-trained models stay within 10 either way. Seed 0 is at 0 (+6 / −6).
  - "Contact at start, no turn", reported on its own as promised: +1 / −8, +1 / −4 and +3 / −2 for the standard models (+5 / −14 pooled), +3 / −1 for the square-trained seed 0.
  - With a square in view, the square-trained model scores 83.5% against 70.0, 74.5 and 74.5%. Most of that is the lead it already has in clean scenes.
  - The squares here are the kind it trained on. Other distractions are untested.

### What the square does to the note

**It makes the model memorise the square's colour.** The swap test: take a frame, change one thing, and see how much the note moves (share of the note's total variance; the shares overlap).

| changed | plain + square | plain (3 models) | IDM + square | IDM (3 models) |
|---|---|---|---|---|
| only the square's colour | 79% | 3–4% | 34% | 7–8% |
| only the square's place | 0% | 0–1% | 0% | 1% |
| the scene behind it | 62% | 100% | 88% | 98% |

The colour never changes within an episode, so it is easy to predict. The place moves, and the note ignores it.

**Does that make the note more lossy?** Readable from the note with a square in view (linear R², 1 = perfect):

| | plain + square | plain | IDM + square | IDM |
|---|---|---|---|---|
| cube height | 0.70 | 0.93–0.94 | 1.00 | 0.97 |
| gripper opening | 0.38 | 0.73–0.79 | 0.99 | 0.90–0.91 |
| gripper yaw (cos) | −0.52 | 0.59–0.65 | 0.99 | 0.97 |
| cube yaw (cos / sin) | unreadable | unreadable | 0.54 / 0.50 | 0.56–0.58 / 0.54–0.60 |

- **Without IDM, yes.** The colour pushes out the gripper and the cube's height.
- **With IDM, not for the cube's position or the gripper.** Cube yaw reads slightly worse with a square in view, and the same as the baselines on clean frames.

### Dream drift on clean frames

Lower is better; 10 steps ahead.

| | plain + square | plain | IDM + square | IDM |
|---|---|---|---|---|
| position, our usual reader (cm) | 8.81 | 1.32–1.58 | 2.58 | 2.19–2.58 |
| position, reader fitted on frames with a square (cm) | 2.29 | 1.32–1.52 | 2.43 | 2.51–2.93 |
| cube yaw, our usual reader (deg) | unreadable | unreadable | 14.2 | 7.1–10.5 |
| cube yaw, reader fitted on frames with a square (deg) | unreadable | unreadable | 12.6 | 6.2–8.8 |

- **Plain + square is not a win**: its drift is worse than all three plain models with either reader. The 8.81 is mostly the reader: on clean frames this model's note uses only about 19 directions (plain: 93), so the usual reader needs very large weights and blows up small errors. 2.29 is the fairer size.
- **IDM + square drifts more in yaw** than all three IDM models with either reader, although it plans better.
- **Rule fixed on 2026-12-19 before seeds 1 and 2 were scored:** an arm's drift is "worse" if all three of its seeds are above the highest baseline seed. An arm that plans better but drifts worse is reported as "plans better, dreams worse on expert clips: not a win under the project's rule", and goes to Caleb.
- One training seed per square-trained model. Nothing here shows why IDM + square plans better.

Numbers: `eval/diag/ddrift/` (swap, lossy, probes_both, offset, constant). Scripts: `scripts/diag/ddrift_*.py`, `dream_offset.py`.

## The progress block (3 seeds, 2026-12-19): the first seed's lead did not hold up

24 of the note's 192 numbers are trained to track how far along the task is. All runs on the A10G, 200 episodes, mean ± 95% CI over seeds 0–2:

| | IDM + progress block | standard IDM |
|---|---|---|
| plans: all episodes | 78.2 ± 2.9% (79.5 / 77.5 / 77.5) | 75.8 ± 2.6% (75.5 / 77.0 / 75.0) |
| plans: cube must move | 65.1 ± 4.6% | 61.3 ± 4.1% |
| plans: cube must also turn | 62.5 ± 13.8% (68.8 / 60.4 / 58.3) | 56.2 ± 9.0% (52.1 / 58.3 / 58.3) |
| position drift after 10 steps | 2.18 ± 0.70 cm | 2.43 ± 0.52 cm |
| yaw drift after 10 steps | 8.6 ± 2.5° | 8.8 ± 4.2° |

- **Seed 0 looked good, seeds 1 and 2 did not repeat it.** Won / lost against the same IDM seed: +10 / −2, +7 / −6, +10 / −5. On turn episodes: +8 / −0, +4 / −3, +3 / −3.
- Pooling all three gives +27 / −13 (p 0.04), but that is not a fair test: seed 0's lead is the reason we trained the other two. Seeds 1 and 2 alone give +17 / −11 (p 0.34).
- **No consistent sign that the planner uses the block.** Leaving it out of the planner's cost hurts seeds 0 and 2 and helps seed 1 (pooled +15 / −21, p 0.41).
- It does no harm either: drift is no worse. There may be a small gain, but three seeds can't show one.

## The ring (none-ring-s0, 2026-12-19): no gain

Part of the notes was shaped as a ring, a natural way to store an angle, in the hope that it would record which way the cube faces. It did not. Cube yaw stays unreadable (linear R² −0.14 / −0.12, like the plain model), planning is no better than plain (63.0% vs 65.5% on the same card, +6 / −11, p 0.33), and the imagination drifts slightly more (1.74 cm after 10 steps vs 1.32 to 1.58 over the three plain seeds). One seed; closed.

## The fovea (idm-fovea-s0, 2026-12-19): no planning gain

The model gets a second, zoomed-in view centred on the robot's hand, like the sharp spot in the middle of human vision. One seed, A10G, 200 episodes:

| | + fovea | standard IDM (s0 / s1 / s2) |
|---|---|---|
| plans: all episodes | 76.0% | 75.5 / 77.0 / 75.0% |
| plans: cube must move | 61.6% | 60.8 / 63.2 / 60.0% |
| plans: cube must also turn | 60.4% | 52.1 / 58.3 / 58.3% |
| cube yaw readable from the notes (R², linear) | 0.76 | 0.66 / 0.64 / 0.66 |
| yaw drift after 10 steps | 3.6° | 9.0 / 7.1 / 10.5° |
| position drift after 10 steps | 2.22 cm | 2.53 / 2.19 / 2.58 cm |

- The notes record the cube's angle better and the imagination keeps it steadier, but the planner solves no more episodes (+11 / −10, +8 / −10 and +12 / −10 against the three IDM seeds).
- It had extra help, too: the zoomed view of the goal picture is centred on where the expert's hand ended up, which the other models are not told.
- Closed at one seed.

## Slow block (seed 0): IDM + slow vs IDM, plain + slow vs plain (scored 2026-12-18)

The planning scores in this section are †.

- **IDM + slow (idm-slow-s0)** is better than idm-s0 on every row at n = 1: planning 79.0 / 66.4 / 62.5 vs 75.5 / 60.8 / 54.2, turn pose15 60% vs 48%, and drift pos_self 2.01 vs 2.53 cm, below all three IDM seeds.
  - **The planning gain alone is not significant.** Episode by episode, it solves 12 that idm-s0 does not and loses 5 (exact sign test p = 0.14).
  - **The drift drop is the firmer part.** On the 43 no-contact must-move episodes: 33% vs 21%.
  - Seeds 1 and 2 are training.
- **Plain + slow (none-slow-s0)** has the steadiest dream of any run (pos_self 1.08 cm), but plans worse than none-s0 (61.5 vs 66.0; 10 wins, 19 losses, p = 0.14). The note still carries no cube yaw, so steadier dreams don't help without IDM.

## Sleep and nap (seed 2), scored 2026-12-18

The seed-2 planning scores behind this section are †. The seed-0 comparison below is not.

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

**Seed 0 repeats it (idm-s0-nap):**
- Drift: position 2.53 → 1.11 cm at k = 10, yaw 8.96 → 3.27°, one-step error −53%.
- Planning, compared on exactly the same episodes and planner seed: 75.0% vs 77.0%. The nap wins 5 episodes and loses 9 (p = 0.42), so no change.
- On the 33 episodes idm-s0 *always* fails, the nap solves only 2. **Halving drift doesn't rescue the episodes where the model is fooled.**
- *Watch:* turn-needed went 58.3 → 47.9 on seed 0. That is 5 episodes out of 48, and seed 2 was flat, so it isn't read as a cost yet. The 600-episode rescoring (about 144 turn-needed episodes) will settle it.

**BatchNorm gap: checked and rejected.** The original models predict *better* on the eval-mode notes than on batch-statistic notes (`scripts/diag/bn_gap.py`; raw numbers in `results/phase3/eval/diag/bn_gap_*`).
- Normalised one-step error: idm-s2 0.0128 eval mode vs 0.0163 batch statistics; none-s2 0.0038 vs 0.0073.
- The nap cut idm-s2's eval-mode error by 55% (to 0.0058), but its batch-statistic error by only 22% (to 0.0127).
- So part of the nap's gain is fitting the predictor to the exact, deterministic notes the planner sees.
- IDM's one-step error is 3.3x plain SIGReg's before the nap. Whether that is predictor lag caused by IDM is settled by the plain-SIGReg naps below: it is.

**Does IDM share anything with the predictor?** The IDM head does not use the action encoder: it reads two notes and outputs the raw action (`regularizers/aux.py`). But its second term (alpha_pid) trains the *predictor* directly, so that the predicted next note lets the head recover the action. During joint training the predictor therefore serves two losses; the nap trains it on prediction alone.

**The nap's drift gain is IDM-specific (three IDM seeds, two plain seeds; scored 2026-12-18).** The test above was whether plain SIGReg's error also halves after a nap. It does not:

| | position drift k = 10 (cm) | yaw drift k = 10 (°) | one-step note error |
|---|---|---|---|
| IDM (s0 / s1 / s2) | 2.43 ± 0.52 (2.53 / 2.19 / 2.57) | 8.8 ± 4.2 | 0.0121 |
| IDM + nap | **1.09 ± 0.06** (1.11 / 1.08 / 1.06) | **3.2 ± 0.6** | 0.0056 |
| plain (s0 / s1 / s2) | 1.47 ± 0.33 (1.58 / 1.50 / 1.32) | 6.4 ± 0.7 | 0.0040 |
| plain + nap (s0, s1; s2 pending) | 1.41, 1.36 | 5.5, 5.9 | 0.0037, 0.0035 |

Mean ± 95% CI over seeds.
- On plain SIGReg the nap changes little: position drift −7 to −10%, one-step error −10 to −12%. On IDM, position drift falls by 55%.
- After a nap, IDM's dream is steadier *in physical units* than plain SIGReg's, with or without a nap. The confidence intervals don't overlap for position or yaw.
- The one-step error in note units stays higher for IDM + nap (0.0056 vs 0.0040). That number is a distance between notes, and IDM's notes are shaped differently, so the physical readers are the fair comparison across arms.
- So "IDM pays in drift" comes from how IDM trains its predictor jointly (the alpha_pid term above), not from what IDM's notes hold. One predictor-only epoch removes it.
- Planning didn't change on any seed (idm-s1: 80.5 vs 80.5, with 10 episodes won and 10 lost; idm-s0: 75.0 vs 77.0; idm-s2: 80.0 vs 79.5).
- The plain + nap three-seed interval will be added when none-s2-nap is scored.

**Caution for the drift rule.** Planning didn't move (79.5 → 80.0) while drift halved. That weakens the assumed link between our drift measure and planning success, which the drift rule relies on.

**Encoder frozen, as intended.** Every reader and health value matches idm-s2: linear and kNN readers exactly, tree readers within 0.0002 (they vary slightly across machines).
