# I01 · Neurogenesis: recycle useless latent slots

**Source:** 🧠 adult neurogenesis (new neurons in the hippocampus) + synaptic pruning (unused connections removed) · **Targets:** partial collapse · **Lit verdict:** Partly done (Plastic-JEPA, unverified) · **Status:** ⭐ next test brief

## Intuition
The brain doesn't keep paying for neurons that do nothing: it prunes them, and in some areas it grows fresh ones that can pick up new jobs. A JEPA latent has 192 slots. Under partial collapse some slots end up carrying nothing useful, and gradient descent rarely rescues them, because a slot that does nothing gets almost no gradient. So: find the useless slots and **reset** them. Re-initialize the encoder/projector weights that feed them and clear their optimizer memory, so they get a fresh chance to pick up something the model is missing, like the small cube.

## Mechanism sketch
- Every N steps, score each slot's usefulness. Two candidate scores:
  - SUR's measure: how much nudging the slot changes the predicted future (see [SUR](../brief.md));
  - the cheaper dead-slot metric we already log: variance or effective rank.
- Reset the bottom k% of slots:
  - re-init the projector's output row (and optionally the last encoder block's matching weights);
  - zero their AdamW moments;
  - optionally give them a short lr boost: the brain's newborn neurons are extra plastic for a few weeks.
- SIGReg keeps the reset slots from staying flat.

## Lit check (2026-12-17)
- Exists in **model-free RL only**: [ReDo, the dormant-neuron reset](https://arxiv.org/abs/2302.12902), [Neuroplastic Expansion](https://arxiv.org/pdf/2410.07994), [plasticity-loss survey](https://arxiv.org/html/2411.04832v3).
- Nothing found for resetting latent dimensions in JEPA, world models or SSL (searched in Phase 0 and again on 2026-12-17).
- Caveat from the survey: it's debated whether dormant units *cause* lost plasticity or are just a symptom.
- **Update 2026-12-17 (evening):** [Plastic-JEPA](https://zenodo.org/records/25219952) (code only, posted 2026-12-15) switches surplus JEPA dimensions off reversibly and lets them "reopen when new structure appears". That is close to recycling latent slots. Its preprint and repo were unreachable (404), so the details are unverified. Verdict moved to **Partly done**. See [I12](I12-keep-what-matters.md).

## How it could fail
- Reset slots may just re-learn the same easy information other slots already carry. Then SIGReg's decorrelation pressure, or SUR, has to push them elsewhere.
- Resets jolt the predictor. Mitigation: reset few slots at a time, and warm up their lr.

## Test sketch
- **Arms:** `sigreg`, `sigreg + idm`, `sigreg + neurogenesis`, `sigreg + idm + neurogenesis`. Cube, 3 seeds.
- **Win:** better cube-position probe and planning success than `sigreg + idm`, with no worse dream drift.
- **Cost:** one LossTerm-style hook (`after_step`) and no extra GPU time.

## Connections
- Uses [SUR](../brief.md)'s usefulness score to pick slots.
- Pairs with [I08 blur-to-sharp](I08-blur-to-sharp.md): grow or recycle slots as finer detail becomes visible.
- Same family as [I06 homeostasis](I06-homeostasis.md).
