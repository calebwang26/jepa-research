# I20 · In-distribution planning: keep CEM near actions the robot was recorded doing

**Source:** 🔧 model-based RL and offline RL (behaviour priors, data-density penalties) · **Targets:** the planner exploiting model error, which we measured directly · **Lit verdict:** Already done for the general idea (cost and sampling priors); data-covariance sampling for CEM partly done (below). This is a **baseline**, not a contribution · **Status:** built (2026-12-18), off by default, eval-only (`scripts/eval_run.py --action-prior {cost,sample,corr}`); no GPU result yet

## Why this idea

The planner (CEM) tries a few hundred action sequences, asks the world model "how close to the goal does each one get you?", keeps the best 30, and repeats 30 times. It trusts the model completely. If the model is wrong about some action sequence in a flattering way, CEM will find that sequence, because flattering mistakes look like the best plans.

Tonight's measurements (`results/phase3/README.md`, "Why IDM still fails" and "Direct measurement"; idm-s0) say this is what happens:

- **Reality leaves the dream at once on failed episodes.** After the first 5 steps of CEM's plan, the frame the simulator really produced is 18.7× the model's one-step error away from what the model dreamed. On successes it is 1.6×. On the expert's own actions the dream stays close (2.7× after 25 steps).
- **Every CEM plan is an unusual action sequence.** We fitted a Gaussian to the recorded 5-step action blocks (25 numbers each, in the planner's normalised space) and measured each block's Mahalanobis distance, a "how many standard deviations from normal, taking correlations into account" number. Expert blocks: about 4. CEM's plans: 9.4 on successes and 11.1 on failures. The 99th percentile of the recording itself is 14.6. So CEM plans live outside the data the model learned from, and the failures live further out.

**Why CEM ends up there.** CEM draws each of a block's 25 numbers as independent noise around zero (mean 0, spread 1). Real action blocks are strongly correlated: the arm's command at one step is close to its command at the next step, and the 5 numbers of one command move together. Independent noise almost never produces such a block. So even CEM's "average" sample is a jerky sequence the robot never performed, and the model has never been taught what happens after it. That is where model errors are largest, and where flattering errors get found.

**The idea:** keep CEM's samples inside the region of action space the data covers. If the diagnosis is right, the plans get less flattering, reality stays closer to the dream, and the episodes that need a real reach and grasp (no contact at the start) succeed more often.

## The three options (one flag, three modes)

All three use one object, `ActionPrior` (`src/jepa_research/action_prior.py`): the mean, covariance, per-number spread and correlation of the recorded 25-number action blocks, fitted with the 200 planning episodes left out. The planner side is `PriorCEMSolver` (`src/jepa_research/prior_cem.py`), a subclass of stable-worldmodel's `CEMSolver`. Nothing in `third_party/` or the installed package is edited.

### A. `cost`: pay for unusual actions

**Intuition.** Keep CEM's search as it is, but change how plans are ranked: a plan that reaches the goal in the dream with odd actions now costs more than one that reaches it with normal actions.

**What it does.** `cost = model_cost + w × penalty`, where `penalty` is the squared Mahalanobis distance of each block divided by 25, averaged over the plan's 5 blocks.

- **Squared, not plain distance.** Half the squared Mahalanobis distance is the negative log-probability of the Gaussian. So the cost reads "how far from the goal, minus w × how likely these actions are under the data": the standard trade-off between a goal and a prior, with one knob. Squared also grows quickly for far-out plans (CEM's 11 costs 4.8 per block, an expert-like 4 costs 0.64), which is the part we want to punish.
- **Divided by 25** so a typical block is worth about 1 and `w` is easy to read.
- **Default `w = 1`.** On idm-s0's audited episodes the expert plan's model cost was a median 2.55 and CEM's 1.17. With `w = 1` the prior adds about 0.6 to the expert's plan and about 4 to CEM's, so the expert plan would now be preferred. That is enough to matter without drowning the goal term. Not tuned; `--action-prior-weight` changes it, and a 3-point check (0.3, 1, 3) is the natural next step if `cost` moves anything.
- **The penalty sits in the solver, not in the model's `get_cost`.** The planner audit calls the model's `get_cost` to score CEM's plan against the expert's. Keeping the penalty out of it means `plan/audit/*` stay in the model's own units, comparable to the clean run's. Only the plans being scored change.

### B. `sample`: start from the data and stay inside it

**Intuition.** Instead of starting the search at "do nothing, with spread 1 in every direction", start it at the average recorded block, with each number's recorded spread, and never let a sample leave a box around the data.

**What it does.** CEM's first mean is the data's mean block (for all 5 blocks of the plan), its first spread is the data's per-number standard deviation, and every sample is clipped to mean ± `k` std (default `k = 3`, `--action-prior-clip`; 0 switches clipping off). The noise is still independent per number, so this fixes the range of actions, not their shape.

### B2. `corr`: sample with the data's correlations

**Intuition.** This is the option the measurement points at. If CEM's plans are unusual because their numbers don't move together the way real commands do, then draw noise that does.

**What it does.** As `sample`, but each block's noise is passed through the Cholesky factor of the data's correlation matrix: `noise @ corr_chol.T`, then scaled by CEM's per-number spread. On the first iteration that spread is the data's, so the samples have **exactly the data covariance** (tested statistically). On later iterations CEM narrows the spread as usual, and the samples keep the data's correlations.

- **Why correlation and not covariance:** CEM learns a per-number spread from its elites, and it should keep doing that. Splitting covariance into spread × correlation lets CEM keep that job while the prior supplies only the shape.
- **Clipping** is on here too (same flag, default 3). At 3 std it barely changes the covariance.

## Leakage

The prior must not have seen the expert's actions for the episodes it is scored on. If it had, it would partly hand the planner the answer.

- `run_planning` fits the statistics on every complete action block of the recording, **excluding every one of the 200 planning episodes** (the same start-state sampling the planner uses, `np.unique(start[ep_col])`).
- `ActionPrior(stats, planning_episodes)` refuses statistics that include any planning episode (`check_no_leak`), and refuses to be built without the list (tested).
- The planner's own action normalisation (LeWM's `StandardScaler` on all recorded actions) is unchanged. It was already in the stock planner and is the same for every arm.

When #59/#60's `planning_episodes()` helper reaches main it computes the same list from the recording; the fit here does not need it because it runs inside `run_planning`, where the sampled starts are already known.

## Default path

- Without `--action-prior`, `run_planning` instantiates LeWM's stock `CEMSolver` exactly as before; `PriorCEMSolver` is not used.
- `PriorCEMSolver` itself, with no prior, gives results bit-identical to the package's `CEMSolver` (same seed, same candidates, same plan, with and without a warm-started prefix; tested). It re-implements `CEMSolver.solve` with three hooks (first distribution, sampling, cost), so that test also guards against the package changing under us.

## How to run

Eval-only. Uses an existing checkpoint, plans the same 200 episodes (seed 42) again with the prior, and writes next to the clean results:

- `plan/actionprior/<tag>/...`: the usual planning summary, plus the contact split (`must_move_nocontact`, `must_move_contact`) and the planner audit (`plan/actionprior/<tag>/audit/...`).
- `planning_episodes_actionprior_<tag>.csv`: per episode, with the audit columns.
- `metrics.json` → `actionprior.<tag>`: the settings used.

`<tag>` is the mode unless `--action-prior-tag` names it (for example `cost-w0.3`, so a weight sweep doesn't overwrite).

```bash
# one run, one mode; --action-prior-only keeps the clean plan/* already in metrics.json
python scripts/eval_run.py --run /scratch/outputs/cube-sigreg-idm-s0 --skip-probes --skip-drift \
    --action-prior corr --action-prior-only
# other settings
... --action-prior cost --action-prior-weight 0.3 --action-prior-tag cost-w0.3 --action-prior-only
... --action-prior sample --action-prior-clip 2 --action-prior-tag sample-k2 --action-prior-only
```

`scripts/eval_summary.py` adds a row `<run> + actionprior <tag>` to "Planning per run" and a section "Action prior (I20)" with clean → prior for the numbers below.

Nonsense combinations exit with a message: a weight in a sampling mode, a clip in cost mode, a negative weight or clip, `--action-prior-only` / `-weight` / `-clip` / `-tag` without `--action-prior`, or `--action-prior` with `--skip-planning`.

### On the eval box (for the lead)

Each planning pass takes about 8 minutes on an L40S (the audit adds a little). 4 runs × 3 modes is 12 passes, about 1.5–2 hours on one box.

1. **The clean audit first.** The gap comparison needs the clean `plan/audit/*` for each run. idm-s0/s1/s2 and idm-slow-s0 were scored before the audit existed, so run `scripts/diag/backfill_audit.py` on them first if that hasn't been done (it adds `plan/audit/*` to metrics.json without touching `plan/*`). The clean no-contact split is read from the run's `planning_episodes.csv`, already in git.
2. **Then the prior:**

```bash
cd /scratch/repo && unset LD_LIBRARY_PATH
for run in cube-sigreg-idm-s0 cube-sigreg-idm-s1 cube-sigreg-idm-s2 cube-sigreg-idm-slow-s0; do
  for mode in corr cost sample; do
    .venv/bin/python scripts/eval_run.py --run /scratch/outputs/$run --skip-probes --skip-drift \
        --action-prior $mode --action-prior-only || echo "FAILED $run $mode"
  done
done 2>&1 | tee /scratch/i20.log
.venv/bin/python scripts/eval_summary.py results/phase3/eval > results/phase3/eval/summary.md
```

`corr` comes first because it is the option the measurement points at. If time is short, `corr` and `cost` on idm-s0 alone (16 minutes) already answer whether the diagnosis holds.

## What would confirm or refute the diagnosis

**Confirms**, on the same checkpoints and episodes, both together:
1. **No-contact must-move success goes up** (`must_move_nocontact/success`; IDM's clean rate is 21–40% across seeds, on about 43 episodes per seed, so look at all three seeds together);
2. **The failures' dream-vs-reality gap goes down** (`audit/gap_k1_over_onestep_failure`, 18.7× clean on idm-s0's first 60 episodes).

The prior's own check, that CEM's blocks get more typical (`audit/ood_cem_failure` from about 11 toward 4), must also hold. Otherwise the option didn't do its job and says nothing about the diagnosis.

**Refutes or complicates:**
- Plans become typical, the gap drops, but success doesn't move. Then the model is wrong even on normal actions near the cube, and the fix belongs in the model (contact: I17, fovea: I07), not the planner.
- Success rises on contact episodes but not on no-contact ones. The prior is just smoothing plans that were already working.
- Success drops overall. The prior is too strong (cost: lower `w`; sample/corr: CEM can't leave the average behaviour, and reaching a cube from far away needs unusual actions). Try `--action-prior-weight 0.3` or `--action-prior-clip 0`.

Single seeds and about 43 no-contact episodes per seed: read differences against the Wilson intervals the summary prints, and pool the three IDM seeds before claiming anything.

## Lit check (2026-12-18, about 9 searches; abstracts opened)

- **Boney et al. 2019**, "Regularizing Trajectory Optimization with Denoising Autoencoders" (NeurIPS; arXiv 1903.11981). Adds α·log p(states, actions) of the data to the planning objective, with the density from a denoising autoencoder, to stop the optimiser exploiting the model. They even try a diagonal Gaussian fitted to the data as a baseline. **Option A is a full-covariance, actions-only version of that baseline.**
- **MBOP**, Argenson & Dulac-Arnold 2020 (ICLR 2021; arXiv 2008.05556). Offline planning whose samples come from a behaviour-cloned policy plus noise ("a prior on action sampling"). Option B with a state-dependent prior.
- **MOPP**, Zhan et al. 2021 (arXiv 2105.07351). Behaviour-policy-guided sampling, and pruning of uncertain (out-of-distribution) rollouts.
- **TD-MPC**, Hansen et al. 2022 (arXiv 2203.04955). The planner mixes samples from a learned policy into its search. TD-MPC2 (arXiv 2310.16828) is the same family.
- **MOPO** (Yu et al. 2020, arXiv 2005.13239) and **MOReL** (Kidambi et al. 2020, arXiv 2005.05951). Offline model-based RL with an uncertainty penalty or a pessimistic model, both against model exploitation. The cost-penalty idea, with model uncertainty instead of distance to the data.
- **PETS**, Chua et al. 2018 (arXiv 1805.12114). Ensembles plus trajectory sampling in CEM, to account for model uncertainty.
- **iCEM**, Pinneri et al. 2020 (arXiv 2008.06389). Coloured (time-correlated) noise in CEM, with samples clipped to the action bounds. It correlates over time per action dimension, not across a block's numbers from the data's covariance.
- **G-JEPA**, Man et al. 2026 (arXiv 2610.28483), and **PRISM**, Wang et al. 2026 (arXiv 2606.07974). Learned action proposals or priors steering latent world-model planners (G-JEPA is a JEPA).

**Verdicts:**
- **A (`cost`): already done.** Boney et al. is the same idea with a richer density.
- **B (`sample`): already done.** Prior-guided sampling is standard in offline planning (MBOP, TD-MPC, MOPP); data mean/std is its simplest state-independent form.
- **B2 (`corr`): partly done.** Correlated noise in CEM exists (iCEM, over time). CEM sampled from an offline dataset's action-block covariance was not found in a few searches.

None of this is new, and that's fine: the point is a baseline that tells us whether the planner or the model is the bottleneck.

## What is tested and what is not

**Tested (CPU, toy world model with a known cost; `tests/test_action_prior.py`):**
- `PriorCEMSolver` without a prior is bit-identical to the package's `CEMSolver`.
- The penalty is 0 at the data mean and equals Mahalanobis² / 25.
- Cost mode adds exactly `w × penalty` and pulls plans toward the data.
- Sample mode starts at the data mean, and clipping holds on every sample.
- Correlated samples have the data covariance (relative error under 5% on 40,000 samples); independent samples don't.
- Statistics that include a planning episode are refused.
- Flag validation, the contact split, and the summary rows.

**Not tested here (needs the GPU box and MuJoCo):** `run_planning` with `action_prior` end to end, which covers the hydra solver config being resolved into `PriorCEMSolver`, the real 25-number blocks, the audit on prior plans, and the timing. The first eval-box pass on idm-s0 is the integration test. Check its log for the line `planner: CEM with action prior {...}` and the action-statistics line, which says how many blocks and episodes the fit used.

## Results

None yet.
