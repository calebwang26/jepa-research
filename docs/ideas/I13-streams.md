# I13 · Streams: give parts of the note a job, each trained by a signal it can't fake

**Source:** 🧠 how the brain sorts useful from useless (specialised areas, efference copy, object permanence, dopamine/critic, neuromodulated gating, sleep) · **Targets:** partial collapse (keep what matters), then dropping what doesn't · **Lit verdict:** Partly done: every single piece exists in a 2026 JEPA paper; the combination with ablations, and any measurement of cube rotation, were not found · **Status:** design (2026-12-18); first flags being built

Full literature report: [`docs/research/brain-inspired-jepa-encoder-signals.md`](../research/brain-inspired-jepa-encoder-signals.md) (notes per strand next to it). Numbers below were read through an automated page reader: re-check any figure in the PDF before quoting it outside this repo.

## Why this idea

What our own runs showed (2026-12-17):
- **Slots have no identity.** Every one of the 192 slots is rebuilt from the other 191 (R² > 0.99) while no two are copies. Judging or resetting single slots (SUR, Evo) acts on an arbitrary basis.
- **The shortage is upstream.** The encoder's output has only tens of independent directions. A method has to change what the encoder is asked for.
- **The one thing that brought rotation in was a grounded signal** (the IDM action head), in a single run that also had old-rule SUR. Unconfirmed until the clean IDM seeds are scored.

What the brain does differently from a plain JEPA:
1. **Areas have jobs.** Different regions answer different questions (where/how to act, what is there, how good is this), so a unit's identity means something.
2. **Each job is trained by a signal the area cannot fake:** the body's own motor commands, the persistence of objects, outcomes over time.
3. **A broadcast "this mattered" signal gates when learning happens.**
4. **Sleep consolidates** without new input.

A plain LeWM has one undivided note trained by "predict your own next note" plus "look Gaussian". Nothing in it asks for a small object's rotation, and the literature now says so directly (below).

## What "useful" means here

A working definition, from the brain's tests and the control literature:

> **Useful = things I can change that stay changed.** Controllable (my actions affect it at some horizon) and persistent (its value now matters for where the episode ends up).

| Kind of information | Controllable | Persistent | Verdict |
|---|---|---|---|
| Arm pose | yes | yes | keep |
| Cube position and rotation | yes (rarely) | yes | keep. Rotation is what LeWM drops |
| Static background, a wallpaper | no | yes | drop |
| Camera noise, a flickering screen | no | no | drop |

Uncontrollable information does not change which plan the planner prefers (its part of the goal distance is the same for every action sequence), so dropping it is about capacity and dream accuracy. **Keeping the useful comes first; dropping the useless is the second phase.**

## The design

The 192-number note is split into fixed blocks (index ranges chosen in advance; nothing about the split receives gradients). Each block has a job and a grounded teacher. The rest of LeWM is unchanged, so the planner and the benchmark protocol are unchanged.

| Part | Brain counterpart | Teacher signal (cannot be silenced by the encoder) | Closest prior work | In a LeWM with SIGReg on Cube? |
|---|---|---|---|---|
| Prediction + SIGReg (whole note) | Predictive cortex, efficient coding | The model's own next note | LeWM, LeJEPA | yes (baseline) |
| **Action head** (IDM) | Efference copy: link what you see to what you did | Recorded actions | Strohm et al. 2610.03137; PLDM; about a dozen 2026 follow-ups | yes (our second baseline) |
| **Persistence block** (`slow`) | Object permanence, the "what" pathway, slow features | Time itself: a variable that differs between episodes but barely changes from frame to frame | Slow SVReg, Ren … LeCun 2611.35007 (reserved slow channels, Cube 87.4 → 89.1 in their table) | with SVReg, not SIGReg; rotation never probed |
| **Progress block** (`prog`) | Critic, dopamine: how far from the outcome | Hindsight: a later frame of the same episode is a goal that was reached; rank frames by how far apart in time they are | Time-to-Goal 2611.05847 (frozen encoder, Cube 32 → 63); SD-JEPA 2605.31111 (subspace, parity); VF-JEPA 2601.00844 (toy mazes, mixed) | through the encoder: not found in 2 searches |
| **Gate** | Noradrenaline / acetylcholine: learn more when something real happened | Error of the grounded heads (action, progress), never the model's own latent error | CAER 2608.30897 (video diffusion); RHO-LOSS; Curious Replay (online RL) | not found in 4 searches |
| **Sleep phase** | Replay and consolidation | Long dreams scored against real encoded futures, encoder frozen | V-JEPA 2-AC rollout loss; Sleep-CWM (workshop, diffusion) | not found in 3 searches |

Two rules taken from negative results in the literature:
- **Dedicated blocks, not the whole note.** A temporal loss on the whole latent removed SD-JEPA's gains, and summing a value loss with the prediction loss hurt in VF-JEPA.
- **The gate must not use latent prediction error.** A model is not surprised by what its encoder dropped (Strohm et al.; "Tunnel Room"), so the gate reads the grounded heads.

Not in this design, noted as the strongest alternatives:
- **Object-centric attention** (GOLeWM 2611.41536): Cube 92.0 vs 67.3 for LeWM in the authors' table, three runs, rotation not measured. A larger architectural change; see [I07](I07-look-where-you-act.md).
- **Play data.** Planning from expert-only data is fragile (OGBench: 99 → 6 without action noise for one method; SpecWM adds 1M noised frames). This is about coverage for the predictor, not about what the encoder keeps. Phase 2 candidate.

## What has to be true for it to count

Measured against `sigreg` and `sigreg + idm`, mean ± 95% CI over ≥ 3 seeds before any claim:
1. **Rotation readable** from the note (held-out linear and tree readers), and from the persistence block alone.
2. **Pose-aware planning success**: cube within 4 cm *and* turned to the goal angle. The benchmark's own success checks position only, so it cannot show rotation.
3. **Dreams not worse**: imagination drift in cm (the `pos_self` measure). Better readers with worse dreams is not a win.
4. **Phase 2, the other half of the thesis:** with a distractor added to the frames (a patch that is fixed per episode, and one that flickers), the distractor should be *less* readable than under plain LeWM while rotation stays readable.

## Build order

One flag per step, off by default, one seed first, three seeds only for what moves measure 1 or 2 without breaking 3.

| Step | Arm | Question |
|---|---|---|
| S1 | `sigreg + bc` (action from one frame) | Is IDM's gain just imitation of the expert? On expert-only data a multi-step inverse model reduces to behaviour cloning (ACRO, Lemma B.1). |
| S2 | `sigreg + slow`, `sigreg + idm + slow` | Does a persistence block bring rotation in, alone or on top of IDM? |
| S3 | `sigreg + prog`, `sigreg + idm + prog` | Does a hindsight critic through the encoder add anything rotation-related, or does it key on the gripper? |
| S4 | `sigreg + idm + slow + prog` | Do the teachers add up or fight? |
| S5 | sleep phase on finished checkpoints (about 1 epoch each) | Does predictor-only dreaming remove the drift that IDM added? |
| S6 | gate | Only if the oracle arm (`cube-sigreg-idm-rs-s0`, weights clips by true rotation) helps; it is the ceiling for any gate. |

## How it could fail

- **The critic keys on the gripper.** Time-to-goal may be readable from arm pose alone, so rotation gains nothing. Predicted in the survey, not yet measured by anyone.
- **Slowness finds something else slow.** Cube position is also slow and far easier to see; the block may fill with it.
- **Teachers fight.** IDM lowered rank and raised drift in our one run; more teachers may make dreams worse.
- **It is a re-combination.** Each part is published. What would be ours is the combination, the ablation and the rotation measurement, and even that needs a proper related-work pass before any claim.
- **Cube may not need it.** Plain SIGReg plans at 87% in the Slow SVReg paper's table; position-only success may already be near its ceiling for reasons unrelated to the encoder.

## Prior work to cite (verified to exist on 2026-12-18 unless marked)

- LeWM probe table: block yaw r = 0.062 linear on OGBench-Cube ([2603.19312](https://arxiv.org/abs/2603.19312)).
- Ren, Wang, Hoang, Kuang, LeCun, *The Content-Geometry Tradeoff in World Models* ([2611.35007](https://arxiv.org/abs/2611.35007)): resting-object pose is lost first; slow channels + gated residual predictor.
- Strohm et al., IDM in JEPA world models ([2610.03137](https://arxiv.org/abs/2610.03137)). Reports no difference on OGBench cube-single in its own protocol.
- Time-to-Goal ([2611.05847](https://arxiv.org/abs/2611.05847)); SD-JEPA ([2605.31111](https://arxiv.org/abs/2605.31111)); VF-JEPA ([2601.00844](https://arxiv.org/abs/2601.00844)); SpecWM ([2610.15429](https://arxiv.org/abs/2610.15429)); Temporal Straightening ([2603.12231](https://arxiv.org/abs/2603.12231)).
- ACRO / AC-State / PPE (multi-step inverse models); Pendharkar, *Predictive Objectives Discard Exogenous Control-Relevant Features* ([2606.30068](https://arxiv.org/abs/2606.30068)).
- GOLeWM ([2611.41536](https://arxiv.org/abs/2611.41536)); CAER ([2608.30897](https://arxiv.org/abs/2608.30897)); RHO-LOSS; Curious Replay.
- LeCun 2022, *A Path Towards Autonomous Machine Intelligence*: the intrinsic cost, critic and configurator modules are absent from every released JEPA system (original text not opened; via lecture notes 2306.02572).
