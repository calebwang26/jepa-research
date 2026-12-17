# Related-work check (Phase 0)

**Date:** 2026-12-16. **Scope:** about an hour of web searching, plus reading the abstract and method section of the closest hits. Full appendices were not read. **This is not exhaustive.** It is enough to decide whether to proceed, not enough to claim novelty in a paper.

## Verdict

**No paper found that does SUR.** "SUR" here means a training loss that gives *every latent dimension* a minimum effect on the *predicted future* (floor), penalizes that effect *growing* along the rollout (ceiling), and *measures* its thresholds rather than learning them, with Lagrange-tuned weights. One paper shares the floor idea in a different form (see A1). Two papers change our plan (B1, B2).

## A. Does anyone already do SUR?

| # | Paper | What it does | Overlap with SUR |
|---|---|---|---|
| A1 | **Sensitivity Shaping for Latent Modeling**, Yu et al., CoRL 2026 ([2606.14585](https://arxiv.org/abs/2606.14585)) | Hinge loss giving the predictor a *minimum* sensitivity to the **action**: "g>0 sets a soft lower target on the squared norm" of ∂F/∂u. Used for out-of-distribution detection. Fixed threshold, fixed weight. | **Partial: the floor idea.** Differences: action (not latent) Jacobian; one aggregate norm (not per dimension); no growth ceiling; no measured thresholds; no Lagrange. **Must cite.** It also warns a global Jacobian floor "may increase local Lipschitz constants and amplify extrapolation errors". That's exactly the risk our ceiling is for. |
| A2 | Jacobian regularization for world models, Fang et al. ([2501.00195](https://arxiv.org/abs/2501.00195)) | Penalizes *large* Jacobians to reduce compounding rollout error | Opposite pressure (ceiling only). Matches the brief. |
| A3 | DSReg, Zheng, Klindt, Balestriero, Schölkopf ([2610.09457](https://arxiv.org/abs/2610.09457)) | Post-hoc rotation making per-latent Jacobian columns *sparse* | Different (pushes effects toward zero, not above a floor) |
| A4 | JaCA, "The Answer Lies Within" ([2612.16033](https://arxiv.org/abs/2612.16033)) | Uses the model's Jacobian w.r.t. a hidden physics variable for test-time inference | Different |
| A5 | QQWorld ([2607.28415](https://arxiv.org/abs/2607.28415)) | Replaces SIGReg's normality test with quantile matching | Different: a SIGReg *alternative*, could be another baseline |
| A6 | DALI ([2508.20294](https://arxiv.org/abs/2508.20294)) | Shows perturbing one latent (gravity) changes imagined rollouts plausibly | A demonstrated property, not a training loss. Matches the brief. |

Searches for intrinsic rewards targeting representation rank and for dormant-unit resets *in world models* found nothing specific. ReDo ([2302.12902](https://arxiv.org/abs/2302.12902)) and follow-ups are all model-free RL. Neither area does SUR.

## B. Papers that change our plan

**B1. "Keeping JEPA World Models Plannable When Little of the Frame Moves"**, Strohm et al., Oct 2026 ([2610.03137](https://arxiv.org/abs/2610.03137)). **The most important hit.**
- On their benchmark SLIM (2D pushing with several small objects), plain LeWM succeeds in **3 of 1,200** trials (0.003). Linear probes can't recover pusher or object positions: ~160 px error vs ~10 px after their fix. That is our problem P3, measured in LeWM itself.
- Their diagnosis: "the isotropic regulariser (SIGReg) prevents global collapse without choosing *which* variance survives". That's nearly word-for-word our motivation.
- Their fix: an **inverse-dynamics (IDM) loss**, a small head that must recover the action from (z_t, z_{t+1}). It raises SLIM success to 0.348 and PushT at 2× horizon from 0.53 to 0.83.
- **Consequences for us:**
  1. Phase 1 headroom is very likely real; there's already published evidence.
  2. **LeWM + IDM must be a baseline.** It's a simpler fix for the same symptom. If SUR can't beat it, SUR has no reason to exist.
  3. SLIM is a ready-made "small details" environment, if its code is released (not yet checked).

**B2. MemWM**, Sun & Zhu, Oct 2026 ([2610.19683](https://arxiv.org/abs/2610.19683)). Adds a learned memory bank to LeWM: +4 points average success. The memory is retrieved from the *current* frame and isn't written at step 0, so it likely can't hold a step-0 cue. **No paper we found tests a step-0 cue over 50–100 steps.** Our cue task looks like a genuine gap.

## C. Also relevant (cite, no plan change)

- "Does LeWorldModel Preserve Local Action Geometry?" ([2610.31716](https://arxiv.org/abs/2610.31716)): LeWM's action sensitivity is roughly ½ (Cube) to ⅘ (Reacher) of the real environment's. That's a model-vs-reality sensitivity comparison close to our `g_max` measurement. (Search snippet only; to read.)
- Predictive Closure, Levy, Lidayan, Goldberg ([2610.27364](https://arxiv.org/abs/2610.27364)): theory of *which* features a JEPA keeps (the most mutually predictive set). Reportedly an independently resampled cue is barely decodable from a JEPA latent. Supports our memory hypothesis (from summary; to verify).
- UWM-JEPA ([2605.25313](https://arxiv.org/abs/2605.25313)): "long-horizon retention remains an open question". Also: "Teacher forcing alone leaves the action pathway inert under a JEPA target."
- Leads not yet read: Delta-JEPA (action-sensitive world models via latent-difference decoding), DWM ([2607.18715](https://arxiv.org/abs/2607.18715)), "SIGReg as variational free energy" ([2607.13612](https://arxiv.org/abs/2607.13612)).

## D. Checking the brief's reference list

All 13 links resolve. Checked against abstracts only.

| Brief says | Actual | OK? |
|---|---|---|
| 2511.08544 LeJEPA/SIGReg | LeJEPA, Balestriero & LeCun; code rbalestr-lab/lejepa | ✅ |
| 2603.19312 LeWM | LeWorldModel, Maes et al.; code lucas-maes/le-wm | ✅ |
| 2603.18202 R2-Dreamer | R2-Dreamer, Morihira et al.; code NM512/r2dreamer | ✅ |
| 2508.20294 DALI | DALI, Röder et al. | ✅ (perturbation shown as a property, not used as a diagnostic tool) |
| 2501.00195 Jacobian reg. | Fang et al. | ✅ |
| **2608.23526** per-direction variance vs rollout damage | **"Correcting a learned physical invariant improves world-model rollouts"**, Bao et al. Projects latents back onto a conserved quantity. | ❌ **Wrong description.** The paper the brief meant is still unidentified. |
| 2606.02572 VISReg | VISReg, Wu et al.; says SIGReg has vanishing gradients under collapse | ✅ |
| 2608.20516 Graph-JEPA category-conditional collapse | Rabby et al. | ✅ |
| 2105.04906 VICReg · 2302.12902 ReDo · 1812.05905 SAC · 1810.00597 GECO | as claimed | ✅ |
| 2301.04104 DreamerV3 (free bits) | DreamerV3, Hafner et al. | ✅ Free bits is in the paper body, not the abstract (not re-checked here) |

## E. Follow-up check, 2026-12-17: per-slot usefulness, grounding, and dormant-slot reset in JEPA

**Question (Caleb):** has anyone done SUR, or a "grounded" version of it in JEPA world models? A grounded version judges each slot's usefulness against a real signal and resets slots that fail ("survival of the fittest").
**Scope:** about an hour. Six JEPA-world-model papers read at the method level (loss equations), plus searches on dormant-unit reset and sensitivity floors. **Not exhaustive.**

**Verdict: nothing found that measures usefulness per slot.** None of the papers below has any of these:
- a per-slot (per-dimension) effect measurement;
- a JVP/Jacobian floor on the effect of latent slots;
- a ceiling on effect growth along the rollout;
- thresholds measured from the model's error or the simulator;
- self-tuning (Lagrange) weights;
- dormant-slot reset in a world-model encoder.

Every one uses fixed, hand-swept weights. **But grounding LeWM in an external signal is now a crowded area.** At least six 2026 papers add one to LeWM, all on OGBench Cube:

| Paper | External signal | Cube success (theirs vs their LeWM) |
|---|---|---|
| PSG-JEPA, Yan et al. ([2608.06799](https://arxiv.org/abs/2608.06799)) | true robot state + joint-angle changes, multi-horizon | 95.0 vs 80.7 at 5 epochs (different planner, GC-IDM). Their IDM baseline: 82.8 |
| PhyLatent, Zeng et al. ([2608.05720](https://arxiv.org/abs/2608.05720)) | privileged state, counterfactual actions (a hinge on predicted separation, **not** per slot), denoising | 81.7 vs 69.7 (SMWM: 83.7) |
| CF-JEPA, Byrd, Wright, Ha ([2610.00727](https://arxiv.org/abs/2610.00727)) | IDM on a fixed 128-dim "controllable" part, adversarial IDM on the other 64 | 0.81 vs 0.74 (SMWM 0.84). The closest to "fitness per part of the latent," but a fixed split |
| Delta-JEPA, Zhang et al. ([2606.31232](https://arxiv.org/abs/2606.31232)) | action decoded from latent *differences* | 79.3 vs 64.1 |
| AVL-JEPA, Qiao et al. ([2610.03587](https://arxiv.org/abs/2610.03587)) | action regression on transition responses + noise invariance | 78.2 vs 73.2 |
| MGC, Chen et al. ([2611.06901](https://arxiv.org/abs/2611.06901)) | optical flow (contrastive) | 76 vs 74 (SMWM 84) |

**Notes:**
- **SMWM** (Ivashkov et al.), IDM on the full latent without SIGReg, is a strong baseline that keeps appearing (Cube ~84). **Not yet read.** We should consider it as a second IDM-style baseline.
- **Sensitivity floors:** still only Sensitivity Shaping (A1). That floor is on the **action** Jacobian (margin 8, Hutchinson probes, weight 0.4), not per latent slot.
- **Dormant-unit reset** (ReDo and follow-ups: [2302.12902](https://arxiv.org/abs/2302.12902), DrM [2310.19668](https://arxiv.org/abs/2310.19668), SingularClip [2608.18319](https://arxiv.org/abs/2608.18319)) is still model-free RL only. Nothing found in JEPA or world-model encoders.
- **"Content–Geometry Tradeoff"** ([agenticlearning.ai](https://agenticlearning.ai/content-geometry-tradeoff/)) has a *variance* floor on random projections plus a per-dimension gate in the predictor. It's related, but it's variance, not effect on the prediction.

**Implications:**
1. "Add an external signal to LeWM" is not new on its own. Our contribution has to be the **per-slot mechanism**: measuring each slot's effect, floor and growth ceiling, grounded per-slot fitness, and reset of unfit slots. A grounded fitness signal is only a means.
2. Cube numbers vary by paper protocol: LeWM is reported at 64–89. Compare only on our own protocol (already our rule).
3. Phase 3/4 targets to beat on Cube, on our protocol: `sigreg + idm` (required). SMWM is worth adding if cheap.
