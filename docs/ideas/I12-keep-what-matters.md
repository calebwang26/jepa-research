# I12 · Keep what matters: reversible, multi-judge slot turnover

**Source:** 🧠 how the brain prunes without losing memories (sleep downscaling, complement tagging, adult neurogenesis, consolidation, degeneracy, replay) · **Targets:** partial collapse (without losing information) · **Lit verdict:** Partly done (pieces exist; Plastic-JEPA overlaps, unverified) · **Status:** proposal; first step is a free measurement

## Why this idea

Evo (I01 as built: wipe a slot that fails a judge, restart it randomly) answers "how do we remove bad slots". Caleb's goal is different: **never lose anything important** while the notes improve. The first runs show why that matters:

- Training already rescues dead slots on its own; Evo fired only twice on Cube.
- The IDM run scored so far (idm-sur-s0; its old-rule SUR was effectively off) has an effective rank of 61 against 93 for plain LeWM (sigreg-none-s0, one seed each), so many slots may be near-copies. Pruning those is tempting.
- But copies may be what makes the cube's position readable to about 1 cm (reader floor 1.10 cm for idm-sur-s0 vs 2.51 cm for sigreg-none-s0), and planning success means ending within 4 cm.
- Evo has one judge (the action). A slot holding something true that the action doesn't reveal can be wiped, and a wipe can't be undone.

The brain prunes heavily but almost never deletes in one irreversible step.

## Brain mechanisms and their JEPA versions

| Brain | What it does | JEPA version |
|---|---|---|
| Sleep downscaling (synaptic homeostasis); complement tagging before microglia remove a synapse | Turn everything down a little; what gets used again recovers. Mark first, remove later. | **Fade, don't wipe.** Gate a candidate slot down over a few thousand steps. If any judge gets worse, restore it. |
| "Use it or lose it" | A connection is kept if any circuit uses it | **Union of judges.** Recycle a slot only if every real-world judge agrees it is useless: the action (IDM), the real future frames (drift), the cube's true position and yaw (probe reader). |
| Adult neurogenesis (dentate gyrus) | New neurons are added, not swapped in; they are extra plastic for a few weeks and pick up what is new | **Grow, then retire.** Add a slot aimed at the largest unexplained error, with a higher learning rate for a while. Retire an old slot only after the new one proves itself. |
| Synaptic consolidation | Proven connections are physically stabilised | **Protect proven slots.** A slot that passes the judges repeatedly gets a lower learning rate and a higher bar for pruning. |
| Degeneracy (Edelman & Gally 2001); population coding | Several different circuits do the same job, for robustness; many noisy neurons averaged give a sharp reading | **Measure before pruning.** Redundant slots may be precision backups. Test removing a *group* of near-copies, not just one. |
| Hippocampal replay | Replay surprising experiences so rare events are not drowned out | Already [I02](I02-reality-surprise.md) (rotation-weighted surprise, run `cube-sigreg-idm-rs-s0`). |

**The combined proposal, "reversible Evo":**
1. Fade a candidate slot gradually while a panel of real-world judges watches.
2. If any judge gets worse, restore the slot and raise its protection.
3. If none do, recycle it into a new slot aimed at the biggest remaining error, with a temporary learning-rate boost.

## Lit check (2026-12-17)

Searches: JEPA + dormant-neuron reset; JEPA + growing latent dimensions; JEPA + pruning / EWC / continual learning; JEPA + surprise-prioritised replay; SSL + reversible gating / redundancy; GradMax-style growth in world models.

- **Plastic-JEPA** ([Zenodo, code only, 2026-12-15](https://zenodo.org/records/25219952)): the closest overlap. "Surplus dimensions are switched off explicitly", reversibly, and "reopen when new structure appears"; "SubspaceAnchor protects only the dimensions earlier tasks use". This covers much of *fade, don't wipe* and *protect proven slots*. The preprint and repo links returned 404, so the mechanism and its judging signal (an "SNR" rule, possibly the model judging itself) are unverified. No results, and no mention of LeWM, Cube or planning. **Re-check before building.**
- **continual-jepa-wm** ([GitHub, code only](https://github.com/SuperMikann/continual-jepa-wm)): built on LeWM. Has predictor "capacity expansion", a frozen old path and a drift trigger, for learning tasks one after another. Growth is in the predictor, not the latent slots; no results published.
- **SE-JEPA** ([arXiv preprint, 2026-11](https://arxiv.org/html/2611.39434)): one slow predictor per domain plus a fast learner, judged by prediction error against recorded actions. Protection at the level of predictors, not latent dimensions.
- Outside JEPA:
  - recycling dead units, [ReDo](https://arxiv.org/abs/2302.12902), in RL;
  - redundancy-targeted plasticity, [PLATE](https://arxiv.org/pdf/2602.03846);
  - firing-rate load balancing with a redundancy measure, [arXiv 2611.32691](https://arxiv.org/pdf/2611.32691);
  - surprise-prioritised replay, [SuRe](https://arxiv.org/html/2511.22367v1), for LLMs;
  - replay for language JEPAs, [ER-JEPA](https://arxiv.org/pdf/2609.36952).
- Not found in JEPA:
  - a union of real-world judges deciding slot survival within one training run;
  - growth of latent slots aimed at the residual error;
  - redundancy treated as precision.
- **Possible twist:** slot turnover judged by *several real-world signals* during a single run, never irreversible. "Not found" is not a novelty claim; a proper related-work check comes first.

## How it could fail

- Gradient descent may already do all of this. Weak slots recovered on their own in our runs.
- Fading slowly makes each decision cost thousands of steps; turnover may be too slow to matter in 5 epochs.
- If redundancy turns out to be precision, there is nothing safe to prune and the idea reduces to protection only.

## Test sketch

1. **Free, first:** on finished checkpoints, silence single slots and groups of near-copies and measure every judge (cube position and yaw readers, drift, a planning subset). This decides whether redundancy is waste or backup. Single-slot results come from the eval's new `health/redundancy` block; groups are a small extension.
2. **If redundancy is waste:** build reversible Evo as an option (off by default) on top of the current Evo. Arms: `sigreg + idm` vs `sigreg + idm + reversible-evo`, Cube, 1 seed, then 3 if it fires sensibly.
3. **Win:** planning success (especially turn_needed) up with no worse imagination drift (`pdrift/k10/pos_self_cm`) and no lost probe information.

## Connections

- Refines [I01 neurogenesis](I01-neurogenesis.md) (the Evo build) from "wipe and restart" to "fade, judge, grow".
- Uses [I10 sleep](I10-sleep.md)'s downscaling as the fading mechanism.
- Protection is a per-slot version of [I06 homeostasis](I06-homeostasis.md)'s set point.
- Replay half is [I02](I02-reality-surprise.md).
