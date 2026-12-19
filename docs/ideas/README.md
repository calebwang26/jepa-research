# Idea Lab

Where the creative agent logs every idea for improving JEPA world models: where the idea came from, whether the literature already has it, and what happened when we tested it. One file per idea; this page is the index and the map.

## The two problems

1. **Collapse and partial collapse.** The encoder can cheat by throwing information away. *Full collapse*: every frame maps to the same vector. *Partial collapse*: it keeps the big, easy things and drops the small ones, like the cube in OGBench Cube. LeWM's SIGReg stops full collapse but doesn't choose *which* information survives.
2. **Grounding.** A JEPA's prediction is scored against its own encoder's view of the next frame, so the encoder partly decides how it gets graded. We want signals the model can't bend: the real environment, actions, outcomes.

> **Low loss is not the goal.** A fully collapsed model has the *lowest* JEPA loss. Ideas are judged by:
> - planning success in the real simulator;
> - linear probes: can we read e.g. the cube's position from the latent?
> - dream drift: do imagined rollouts stay close to what really happens?
>
> Every test compares against `sigreg` and `sigreg + idm`.

## Where ideas come from

No idea comes from nowhere. Each one is transplanted from one of two places:

- 🧠 **The brain**: how it stays general on about 20 watts (neurogenesis, pruning, homeostasis, foveated vision, sleep, development).
- 🔧 **Other model families**: tricks that work in LLMs, RL, diffusion and so on, but haven't been tried in JEPA world models.

## Process

1. **Idea**: write it down, with its source and the problem it targets.
2. **Lit check**: web searches plus abstracts. The verdict is one of:
   - **Open**: nothing found.
   - **Partly done**: pieces exist, and we note our twist.
   - **Done**: we note its weakness and look for a different direction.
3. **Test brief**: what to build, what to compare against, and what counts as a win.
4. **Test**: a new chat or branch. The result is written back into the idea's file.

Lit checks aren't exhaustive. "Open" means "not found yet", never a novelty claim.

## Index

| ID | Idea | Source | Targets | Lit verdict | Status |
|---|---|---|---|---|---|
| [I01](I01-neurogenesis.md) | Neurogenesis: recycle useless latent slots | 🧠 adult neurogenesis + pruning | partial collapse | Partly done (Plastic-JEPA, unverified) | built as Evo; runs in eval |
| [I12](I12-keep-what-matters.md) | Keep what matters: reversible, multi-judge slot turnover | 🧠 sleep downscaling, tagging, neurogenesis, consolidation, degeneracy | partial collapse without losing information | Partly done (Plastic-JEPA overlaps) | ⭐ first step: redundancy group-removal test (free) |
| [I13](I13-streams.md) | Streams: blocks of the note with jobs, each taught by a signal it can't fake (action, persistence, hindsight progress), plus a grounded gate and a sleep phase | 🧠 specialised areas, efference copy, object permanence, critic, neuromodulation, sleep | partial collapse, then dropping the useless | Partly done (each piece is in a 2026 JEPA paper; combination, ablation and rotation measurement not found) | ⭐ design; first flags being built |
| [I16](I16-precision-planning.md) | Precision-weighted planning: weight each note dimension in the goal cost by how reliably the model imagines it | 🧠 predictive coding (precision weighting) | dream drift as the planner feels it | Partly done (Latent Projection 2610.26979: hard cut on frozen LeWM) | 🔧 built (`--precision`), awaiting GPU planning |
| [I17](I17-body-and-contact.md) | Body block + contact gate: a reserved block learns the robot's own body (forward model of proprio); the rest of the note is predicted to stay put unless the gripper touches | 🧠 parietal body schema, object permanence | partial collapse (rotation), dream drift, contact (the planning bottleneck) | Partly done (PSG-JEPA, 2610.01224, GateL0RD, Modeling What Changes) | 🔧 built: `streams.body` (`-body`), `predictor.contact_gate` (`-cgate`); first launch `cube-sigreg-idm-body-cgate-s0` |
| [I15](I15-compass-ring.md) | Compass ring: a few angle pairs in the note, turned each step by a learned angle (path integration), with circular uniformity instead of SIGReg | 🧠 head-direction cells | partial collapse of rotation (cube yaw) | Partly done (rotation-based latents and JEPA predictors exist; this combination not found in a few searches) | 🔧 built (`streams.ring.enabled`), awaiting GPU arms |
| [I18](I18-theta-sweeps.md) | Theta sweeps: rehearse multi-step dreams while awake | 🧠 hippocampal theta sequences | dream drift | Partly done (multi-step latent losses standard; not found in a SIGReg LeWM in a few searches) | already on main as `-roll<k>` (PR #51); note + lit check |
| [I14](I14-snap-back.md) | Snap-back: pull every imagined note back toward real notes (kNN memory, denoiser, or a learned corrector of the predictor's own errors), on a frozen run | 🧠 CA3 pattern completion, head-direction attractors, cerebellum | dream drift | Partly done (pieces exist; the combination not found in a few searches) | 🔧 built, awaiting GPU eval |
| [I19](I19-consolidation.md) | Consolidation: imagine with a slow (EMA) copy of the weights | 🧠 complementary learning systems | dream drift | Partly done (EMA weights standard; imagining with one and measuring drift not found in a few searches) | built (`consolidate.enabled`), rides along on other runs |
| [I02](I02-reality-surprise.md) | Learn harder from *real* surprise | 🧠 dopamine / norepinephrine | partial collapse, grounding | Partly done | 🔧 switch built (`surprise.enabled`), awaiting GPU arm |
| [I07](I07-look-where-you-act.md) | Look where you act: a foveal second view | 🧠 foveal vision, eye-hand coordination | partial collapse (small objects), efficiency | Partly done | built (`data.fovea`, run suffix `-fovea`); first run cube-sigreg-idm-fovea-s0 |
| [I08](I08-blur-to-sharp.md) | Blur-to-sharp developmental curriculum | 🧠 infant visual acuity | partial collapse | Partly done | candidate (pairs with I01) |
| [I09](I09-planning-outcome-grounding.md) | Ground the model on real planning success | 🔧 RLVR (LLMs) + evolution strategies | grounding | Partly done | parked (GPU-expensive) |
| [I06](I06-homeostasis.md) | Homeostatic / BCM sliding threshold per slot | 🧠 homeostatic plasticity | partial collapse | Mostly covered | folded into SUR's framing |
| [I03](I03-sensor-grounding.md) | Predict real sensors (actions, proprio, physics) | 🧠 touch/body sense | grounding | **Done** | skip; IDM is our baseline |
| [I04](I04-efference-copy.md) | Efference copy: predict only the unexplained part | 🧠 reafference | grounding | **Done** | skip |
| [I05](I05-evolution.md) | Evolve the regularizer settings / architecture | 🔧 evolution (LLM papers), PBT | both | Done (as a tool) | parked |
| [I10](I10-sleep.md) | Sleep phase: offline replay and downscaling | 🧠 sleep / synaptic homeostasis | dream drift | Not in world models | low priority |
| [I11](I11-matryoshka.md) | Matryoshka: order slots by importance | 🔧 Matryoshka / nested dropout | partial collapse | Done-ish | skip |
| [I22](I22-reality-fitness.md) | Reality fitness: plan only with the note directions where the planner's own predictions came true | Caleb's use-it-or-lose-it thesis | dream-wrong planning failures | Partly done (as I16) | 🔧 stage 1 built, results pending |

## Concept map

How the ideas connect: arrows mean "builds on" or "combines well with"; dotted lines mean "is a cheaper/expensive version of".

```mermaid
graph LR
  PC((Partial collapse)):::problem
  GR((Grounding)):::problem
  SUR[SUR: per-slot usefulness floor]:::ours
  IDM[IDM baseline]:::ours

  I01[I01 Neurogenesis] --> PC
  I06[I06 Homeostasis] -.same principle.- SUR
  SUR --> PC
  SUR -- measures which slots are useless --> I01
  I08[I08 Blur-to-sharp] -- new detail appears, grow new slots --> I01
  I07[I07 Look where you act] --> PC
  I02[I02 Real surprise] --> PC
  I02 --> GR
  I07 -- where to look = where real change is --> I02
  I03[I03 Sensor heads] --> GR
  IDM -.an instance of.- I03
  I09[I09 Planning-outcome grounding] --> GR
  I05[I05 Evolution] -.gradient-free optimizer for.- I09
  I04[I04 Efference copy] --> GR
  I10[I10 Sleep] --> DD((Dream drift)):::problem
  I11[I11 Matryoshka] --> PC
  I12[I12 Keep what matters] -- fade, judge, grow --> I01
  I10 -- downscaling as the fade --> I12
  I12 --> PC

  classDef problem fill:#fde,stroke:#a36;
  classDef ours fill:#def,stroke:#36a;
```

## Log

- **2026-12-17**:
  - Lab started.
  - First lit sweep: 12 web searches over 11 ideas.
  - Notion was the first choice, but the workspace has hit its free block limit, so the lab lives here (readable on GitHub, or as a linked graph in Obsidian).
- **2026-12-17 (evening)**:
  - I12 added: Caleb's goal is to never lose anything important, so pruning should be reversible and judged by several real-world signals.
  - Lit sweep of 7 searches: Plastic-JEPA (2026-12-15, code only) overlaps I01/I12. I01 moved to Partly done.
- **2026-12-18**:
  - I13 added after a five-strand literature survey (report in `docs/research/`). The cube-rotation gap is in LeWM's own probe table, and a LeCun-group paper (2611.35007) studies the same failure; SUR/Evo's unit (single slots) has no identity, so I13 gives fixed blocks of the note a job each.
  - Correction for all idea files: Cube planning success checks position only. Rotation claims need the yaw readers or the pose-aware success measure.
  - I14 snap-back built: an eval-time clean-up of every imagined note for a frozen run (knn / dae / resid), aimed at IDM's extra drift. Fitted on training episodes only; scored next to the plain eval of the same checkpoint with the drift rule.
  - I16 built: precision-weighted planning on a frozen checkpoint (`scripts/precision_fit.py`, `eval_run.py --precision`). Weights do not depend on the candidate plan by default (otherwise CEM is rewarded for picking actions that make the model unsure). Settings are chosen on dev rows 200–599 and reported on the first 200 (needs `--plan-extra`, PR #68); a fit is tied to its checkpoint and recording.
  - I17 built (body block + contact gate). Our IDM eval: 110 of 129 must-move failures are "the cube barely moved", and success is 83% with the gripper in contact at the start vs 32% without, so contact is the bottleneck. Prior work: both halves partly done; the main risk (2610.01224: hand-only supervision pushed the cube out) is why the body loss sits on its own block.
- **2026-12-18 (I19)**: consolidation built: a slow weight average kept during training (decay 0.9999, from 10% of training), written as `<run>-cons` beside each run so the eval scores fast vs slow from one training run. No arm of its own; it rides along.
