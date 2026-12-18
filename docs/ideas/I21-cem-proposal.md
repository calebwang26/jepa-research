# I21 · Habit proposes, planner refines: a learned first guess for CEM

**Source:** 🧠 habits + deliberation (a fast learned reflex suggests, slow search checks) · 🔧 policy-seeded MPC (POPLIN, TD-MPC) · **Targets:** planning (search, not the world model) · **Lit verdict:** Done (standard practice; no novelty claim) · **Status:** built (`run_planning(..., proposal=...)`, `scripts/diag/proposal_eval.py`), not yet run

## Intuition
Our planner is CEM. To pick 25 actions it throws 300 random guesses around a "best guess so far", keeps the 30 that the world model says get closest to the goal, moves the best guess to their average, and repeats 30 times. LeWM starts that best guess at **all zeros**, which means "no idea, start from standing still". The search can only improve the region it starts in. If the right move needs a big swing (reach around the cube, turn it), 30 rounds of nudging from zero may never get there. It settles in the nearest valley of the cost instead (a "basin").

People don't plan from nothing. A habit suggests a move first ("when the cube looks like this and I want it like that, I usually reach like so") and deliberate thought then checks and adjusts it. I21 gives the planner such a habit: a small network that looks at the same two things the planner looks at, the **note** (embedding) of the current frame and the note of the goal frame, and outputs a full 25-action plan. CEM then starts its search **from that plan** instead of from zeros. The world model is not changed at all. The habit only decides where the search starts, and CEM still keeps only what the world model scores well.

## Evidence that motivated it (plain SIGReg, `cube-sigreg-none-s0`, 200 episodes, episode seeding)
- **CEM started at the expert's recorded plan reached 97.5% success vs 64% from a blind start.** This is NOT A SCORE: the expert plan is the answer key. It does show that the same world model and cost can find a working plan when the search starts in the right place.
- **Doubling CEM's iterations found cheaper plans but did not raise success** (more samples: +4 points, not significant). So the failures are mostly about *which basin the search starts in*, not about running out of search steps.
- I21 asks whether a guess that is **learned, without the answer key**, recovers part of that 97.5 − 64 gap.

## What is built
- `src/jepa_research/proposal.py`
  - `ProposalHead`: an MLP, (current note, goal note) → plan (5 blocks × 25 numbers) in the planner's normalised action space. Inputs are standardised with the training notes' statistics. No batch norm or dropout, so an env's plan depends only on its own notes.
  - `train_proposal`: encodes frames of **training episodes only** (every 5th row by default, batched, never all pixels in memory) with the frozen world model. It builds pairs the way the planner samples them (start row r, goal row r + 25) and regresses the expert's next 25 recorded actions with MSE, normalised exactly like the planner's (`expert_targets` == `expert_action_plan`). It caps training pairs (default 200k) by picking whole episodes. It **refuses** if any validation episode is in the training set. It saves `proposal_head.pt` and `proposal_head.json`, which hold the run name, checkpoint, excluded (validation) episode ids with hash and count, the training-episode hash and count, the action normalisation, an encoder fingerprint, and the regression report.
  - `ProposalInit`: wraps the solver so that **every** solve starts from the head's plan (it replaces the warm start). The planner's own notes come from the planner's info dict, one env at a time.
- `run_planning(..., proposal=<head or path>, proposal_mode=...)`:
  - `init`: CEM's starting mean = the head's plan. CEM refines as usual.
  - `only`: pure imitation control. The head's plan is executed and CEM does not run.
  - `shuffled`: control. CEM starts from the head's plan for **another** env of the same batch (fixed partner, from a different episode when possible). If this does as well as `init`, the head is supplying an average motion, not episode or goal information. It needs at least 2 envs per batch, and it refuses otherwise.
  - `shuffled_goal`: control. Each env keeps its **own** current note, and only the goal note is swapped with the partner's (same partner rule, same 2-env rule). If this does as well as `init`, the head plans from the current frame alone and ignores the goal.
  - The proposal is refused together with `oracle_init`, with a random policy, with distractor or fovea runs, when the head's horizon, block, goal offset or action normalisation differ from the planner's, when the head was trained on another model's notes (encoder fingerprint), and **without held-out start rows**.
  - It works with `seeding='episode'` (the default). The injected mean is per env and is sliced per env by `EpisodeSeeding`, so results do not depend on the batch (tested).
- `run_planning(..., start_episodes=...)`: start rows only from those episodes, drawn by a separate seeded generator (`sample_start_rows`). The default draw is unchanged (tested against the old formula).

## Evaluation rules
1. Plan **only** on 200 start rows from the trainer's 1,000 **validation** episodes (`start_episodes = val_episodes`). The head never trained on them. The blind baseline is scored on **the same 200 rows**.
2. Per-episode seeding for every mode, so the modes differ only in where CEM starts.
3. Report success for all / must_move / turn_needed per mode, and paired won/lost against blind with an exact sign test.
4. Report the head's held-out regression error against a predict-the-mean baseline (and against zeros, where the blind planner starts). If the head does not beat the mean on held-out episodes, a planning gain from `init` is suspect.
5. Read the controls: `init` > blind and `init` > `shuffled` means the guess carries episode-specific information. `init` > `shuffled_goal` means it uses the goal, not just the current frame. `only` shows how much is plain imitation; if `only` ≈ `init`, the search adds nothing.
6. One model and seed is a pilot. A claim needs ≥ 3 seeds with mean ± 95% CI (CLAUDE.md), and the baselines `sigreg` and `sigreg + idm`.

Run on a box:
```
PYTHONPATH=src python scripts/diag/proposal_eval.py --run /scratch/outputs/cube-sigreg-none-s0 \
    --h5 /scratch/cube_single_expert.h5 --out /scratch/i21/cube-sigreg-none-s0
```

## Related work (checked 2026-12-18)
Seeding a sampling-based MPC planner with a learned policy is standard practice. [POPLIN](https://arxiv.org/abs/1906.08649) (Wang & Ba, 2019) is the closest. Its POPLIN-A-Init variant uses a policy network "only to propose the initialization of the action sequences" and then runs CEM on noise around that proposal, which is what our `init` mode does. [TD-MPC](https://arxiv.org/abs/2203.04955) (Hansen, Wang & Su, ICML 2022) adds trajectories sampled from its learned policy to MPPI's samples ("policy-guided trajectory optimization", about 5% of samples). [TD-MPC2](https://arxiv.org/abs/2310.16828) (Hansen, Su & Wang, ICLR 2024) keeps this as "MPC with a policy prior", where a fraction of the action sequences come from the policy prior. The differences here are small and practical. Our proposal is goal-conditioned, trained by imitation on frozen JEPA notes (not by RL), and used as CEM's starting mean in LeWM's planner. **No novelty claim.** This is a planning fix for diagnosing where our world models fail, not a contribution.

## How it could fail
- **Imitation copies the average.** If the head regresses to the mean motion, `init` ≈ `shuffled` ≈ blind. The held-out r² and the `shuffled` control catch this. If it ignores the goal, `init` ≈ `shuffled_goal`.
- **Search drifts back to the wrong basin.** CEM's variance is 1 in normalised units, which is wide compared with a good proposal, so 30 iterations may wander off it. A follow-up could start with a narrower variance (not built).
- **Real gain, wrong place.** A better start helps planning on every world model, including SIGReg, so it does not by itself show that SUR's notes are better. Compare arms with the same proposal setup.
