# I16 · Precision-weighted planning: turn down what the model imagines badly

**Source:** 🧠 predictive coding: prediction errors are weighted by their expected precision · **Targets:** dream drift as the planner feels it (planning success without retraining) · **Lit verdict:** Partly done (Latent Projection 2610.26979 is the closest: a hard cut to low-uncertainty directions on a frozen LeWM) · **Status:** built (2026-12-18, branch `i16/precision`); needs a GPU planning run

## Why this idea

The planner (CEM) tries a few hundred action sequences. For each one the predictor imagines the note 5 steps ahead, and the sequence's score is how far that imagined note is from the goal's note: the sum over all 192 dimensions of (imagined − goal)². Every dimension counts the same.

But the imagination is not equally good in every dimension. Some parts of the note are predicted well 5 steps ahead; others drift until they are close to a guess. When the planner counts a guessed dimension as much as a reliable one, it can pick action sequences because of noise in the guessed dimensions, not because they really bring the cube closer to the goal.

The brain's version: in predictive coding, each prediction error is multiplied by its *precision* (1 / expected variance). A channel known to be unreliable is turned down, not ignored. Attention is often described this way: raising the precision of the channels you trust.

So the question: if the planner weights each dimension by how reliably the model imagines it, does planning succeed more often, with the same checkpoint and no retraining?

## What was built

All on a finished run; nothing in the world model changes.

**1. Measure the imagination's error per dimension** (`scripts/precision_fit.py`, `src/jepa_research/precision.py`). Encoder and predictor frozen. On recorded training clips, imagine k = 1..5 steps ahead *exactly as the planner does* (LeWM's rollout: start from 1 real note, the predictor's window of 3 notes, the recorded actions; a test checks it equals LeWM's rollout) and compare with the encoder's notes of the real future frames.
- `--mode static`: the mean squared error per dimension at each k. Nothing is trained.
- `--mode head`: a small network predicts the per-dimension log-variance from the **current real note** and k, trained with the Gaussian negative log-likelihood against the real future notes. It can say "from this kind of scene, these dimensions are hard".
- `--basis pca`: the same in the main directions of the errors. Errors in different dimensions are correlated, and a per-dimension weighting ignores that; in the error's own eigenbasis it doesn't.

**No leakage: nothing the weights are fitted on is ever scored.** The weights and the head are fitted on the run's **training episodes only**, minus two sets kept out whole:
- the **held-out episodes**, exactly the ones `scripts/eval_run.py` holds out for probes and drift (`evaluation.val_episodes`, same `data_seed`). They are used only to report calibration;
- the **planning episodes**, i.e. every episode that contains one of the planner's 200 start states (seed 42). They are recomputed with the same sampling as `run_planning` (`cube_planning.start_rows` / `planning_episodes`, copied from I14's PR #59 so both use one function).

The fit stops if any of these overlap. Its json lists the fit episodes, the held-out ones and the excluded planning episodes, with their plan seed, count and a hash. `eval_run.py --precision` recomputes the planning episodes for its own `--plan-episodes`/`--plan-seed` and **refuses to run** if the file was fitted on any of them, or if its list of fit episodes is missing, empty, or does not match the hash saved at fit time.

**The file belongs to one checkpoint and one recording.** An error profile measured on epoch 5 says nothing certain about epoch 10, and "episode 17" only means something in one recording. So the fit saves the identity of both, and the eval refuses the file if either differs:
- checkpoint: size and sha256 of the weights file (plus run, epoch and path, for the error message);
- recording: file size and a hash of the episode index and a sample of the action rows.

Paths and dates are saved but not compared, so a run or recording copied to another machine still works.

Output: `<run>/precision/<name>.pt` and a `.json` with the settings, the variance per dimension at every k, and **calibration per horizon** on training and held-out clips: the predicted vs the actual squared error (ratio 1 = calibrated), the mean of error² / predicted variance, the NLL, and whether the predicted ranking of dimensions matches the actual one.

**2. Plan with it** (`run_planning(..., precision=...)`, `scripts/eval_run.py --precision ...`). The goal cost becomes

  cost = Σ_d w_d (imagined_d − goal_d)², with w_d ∝ 1 / σ_d²

using σ² at the planning horizon (k = 5). Two safeguards:
- **Mean weight 1**, so the cost keeps its scale. If every dimension is equally reliable, every weight is exactly 1 and the cost is LeWM's own (tested bit for bit).
- **A floor and a cap**, w in [0.25, 4]. No dimension is ever switched off. Prior work found that Cube's height and gripper information lives in low-variance directions; dropping a direction the task needs would hurt.

The swap happens on the loaded model object only: LeWM's `get_cost` calls `self.criterion`, and we replace that method on the instance (never editing LeWM or stable-worldmodel). A test runs stable-worldmodel's real CEM solver on a tiny model and checks that it calls our cost.

## The gaming problem, and why the default weights cannot depend on the plan

The original brief let the head read the *imagined* note. Then σ depends on the candidate actions, and the planner can make its cost small by picking actions that make the model **unsure** (a large σ shrinks that dimension's weight). That rewards exactly the wrong thing.

So:
- **Default:** weights that do not depend on the candidate: `static` (one weight per dimension) or a head that sees only the current real note. Every candidate is judged with the same weights.
- **Optional, guarded:** `--head-input pred` makes σ depend on the candidate. Then planning must use `--precision-mode nll`, the full Gaussian likelihood Σ (imagined − goal)²/σ² + Σ log σ²; the log term charges for claimed uncertainty. σ² is also kept within [reference/4, 4 × reference]. `--precision-penalty λ` (default 0) adds λ × Σ log σ² over the imagined steps, a preference for predictable trajectories; it is refused unless σ depends on the candidate (otherwise it would add the same number to every candidate).

## Protocol: choose on the dev rows, report on the first 200

There are several knobs: fit mode (`static`/`head`), basis (`raw`/`pca`), head input, cost mode (`weighted`/`nll`) and penalty. If we try them all on the same 200 planning episodes and report the best one, part of its lead is luck: with about ±7 points of noise per score, the best of several equal settings looks better than the clean planner for no reason. That is tuning on the test set. So:

1. **Choose on the dev split.** Plan 600 rows (`--plan-extra 400 --plan-seeding episode`) and compare settings on **rows 200–599 only**.
2. **Report on rows 0–199**, the usual 200 episodes (seed 42), for the one setting chosen, against clean planning on the same rows with the same seeding and batch.
3. **Rows 0–199 never decide anything.** If several settings were scored on them anyway, report all of them and say so.
4. Fix the setting on one seed's checkpoint, then use it unchanged for the other seeds and for both `sigreg` and `sigreg + idm`.

`eval_run.py` writes this rule into `metrics.json` (`precision.protocol`) as a reminder. Nothing in the code can tell which rows a setting was chosen on, so keeping to it is up to whoever runs it.

**Not possible yet: `--plan-extra` comes with PR #68** (`p6/eval`), which is not on main. Until it lands, don't pick a setting by its score: run the default (`static`, raw, `weighted`) on the 200 rows and report that. When it lands, this branch needs two changes before the dev split is usable:
- **The fit must also exclude the episodes of rows 200–599.** Today it keeps out only the first 200 starts' episodes. The extra rows come from a separate random draw, so `--plan-episodes 600` does not cover them. Without this the dev scores would be on episodes the weights were fitted on.
- The eval's leak check and the `--precision-only` check must cover the extra rows too.

## What has to be true for it to count

Same checkpoint, same 200 episodes (seed 42), clean vs precision-weighted planning:
1. **Planning success up** on `must_move` and `turn_needed`, and pose-aware success not down, beyond the 95% Wilson interval over episodes (`eval_summary.py` shows the two rows next to each other).
2. On **`sigreg` and `sigreg + idm`**, ideally on ≥ 3 seeds before any claim. IDM's dreams drift about twice as far as plain SIGReg's, so if precision helps anywhere it should help IDM more.
3. **Calibration is reasonable** on held-out clips (predicted/actual squared error near 1, dimension ranking correlated). If the error ranking does not hold on new clips, the weights are noise.

Drift and probes do not change (the model is not touched); they are not part of the comparison.

## How it could fail

- **The weights are nearly flat.** If the imagination is about equally bad in every dimension, all weights end up near 1 and nothing changes. The fit's json reports the spread (`planning_horizon_weights`).
- **The reliable dimensions are not the useful ones.** The arm is easy to predict; the cube's rotation is hard. Turning down the hard dimensions may turn down exactly what `turn_needed` needs. The floor limits this; the turn_needed rows will show it.
- **Static weights are too coarse.** Which dimensions drift depends on the scene (cube touched or not). That is what the head is for.
- **Uncertainty decays over rollouts.** "Nothing to Disagree About" (2611.38748) reports that uncertainty rankings degrade as rollouts get longer; we fit at the planner's own horizon, but the warning stands.

## How to run (eval box, GPU)

```bash
python scripts/precision_fit.py --run /scratch/outputs/cube-sigreg-idm-s0                  # static, ~2 min
python scripts/precision_fit.py --run /scratch/outputs/cube-sigreg-idm-s0 --mode head      # + ~1 min
python scripts/eval_run.py --run /scratch/outputs/cube-sigreg-idm-s0 --skip-probes --skip-drift \
    --precision static --precision-only                                                     # ~8 min (one planning pass)
```

Fit with the same `--plan-episodes`/`--plan-seed` as the eval (defaults 200/42 on both); otherwise the eval can refuse the file as leaky. `--precision-only` keeps the clean `plan/*` already in `metrics.json`, and refuses if that was scored with another episode count, seed, CEM seeding, batch, checkpoint or recording, or by an older `eval_run.py` that did not record them (then drop the flag and plan both). It writes `plan/precision/*` plus `planning_episodes_precision.csv`. One precision file per eval folder at a time (the keys are `plan/precision/*` whichever file was used; `metrics.json` records which in `precision`).

## Prior work (from the coordinator's check, 2026-12-18; no novelty claim)

TODO: the Phase 0 related-work check decides what, if anything, is ours. Until then: no novelty claims.

Verdict so far: **partly done.**
- Jang & Ryoo, *Latent Projection for Latent Planning* ([2610.26979](https://arxiv.org/abs/2610.26979)): frozen LeWM, Cube included. Restricts the goal cost to the top-k least-uncertain eigendirections of a fitted linear dynamics model. A hard cut, uncertainty from a linear model, no dependence on state or horizon. The closest work.
- Sobal et al., PLDM ([2502.14819](https://arxiv.org/abs/2502.14819)): planning cost plus β × ensemble variance, i.e. our penalty variant.
- Learned goal metrics for LeWM ([2612.01869](https://arxiv.org/abs/2612.01869)); trajectory reachability cost ([2605.22164](https://arxiv.org/abs/2605.22164)); post-hoc uncertainty readout on frozen world models ([2611.41027](https://arxiv.org/abs/2611.41027)); S-JEPA, planning as likelihood ([2611.39990](https://arxiv.org/abs/2611.39990)); VJEPA ([2601.14354](https://arxiv.org/abs/2601.14354)).
- PETS ([1805.12114](https://arxiv.org/abs/1805.12114)) and MOPO ([2005.13239](https://arxiv.org/abs/2005.13239)): uncertainty-aware model-based RL.
- Warnings: *Nothing to Disagree About* ([2611.38748](https://arxiv.org/abs/2611.38748)), uncertainty ranking decays over rollouts; *Biased Dreams* ([2604.25416](https://arxiv.org/abs/2604.25416)); *Why model uncertainty fails as a risk signal* ([2607.16591](https://arxiv.org/abs/2607.16591)).
- Not found in a few searches: soft per-dimension precision weights fitted after training by Gaussian NLL against real encoded futures, depending on horizon (and optionally on the current state). Not a claim.

## Results

None yet: needs GPU planning (the lead runs it on the eval box).
