# Worker brief: streams (I13)

You are a **worker chat**. The master agent is the Claude Code session **jepa-research-64** ("JEPA Research Brief"). It sets direction with Caleb, reviews every PR, merges and launches all AWS runs.
- You never merge and never launch cloud resources. This job is CPU-only.
- Report with `SendMessage` to `jepa-research-64`: design questions that change the plan, and each PR when ready, with the exact launch overrides and resulting run name.
- Caleb may talk to you directly; his word overrides this brief.

## Read first
- `docs/ideas/I13-streams.md` (the design and why), `CLAUDE.md`, the README decision log.
- `src/jepa_research/train.py`, `regularizers/{base,aux,evo}.py`, `data.py`, `configs/{base,cube}.yaml`, `tests/test_resume.py`.
- Don't edit `third_party/le-wm`; wrap it from `src/`. The model's architecture and checkpoint format must not change in S1–S3, so the eval pipeline keeps working untouched.

## Rules for every step
- Off by default; existing arms bit-identical (test it). No new state unless the flag is on. Resume must work (add the arm to `tests/test_resume.py`).
- New `train.csv` columns must not break resumed runs (see `runlog.py`, PR #36).
- Block index ranges are fixed in config and never receive gradients. Same for any weight or threshold.
- One PR per step. Add a dated decision-log entry in `README.md`. No novelty claims; cite the prior work listed in I13.
- Run names get a suffix per flag so arms can't collide.
- Keep the step time close to the IDM arm's (about 0.35 s/step on an A10G); say so if a step adds more than about 15%.

## S1 · Behaviour-cloning control (`aux_loss=bc`)
- A head that predicts `a_t` from `z_t` alone (one frame's note), same width and loss weight as the IDM head, gradient into the encoder.
- Purpose: on expert data an inverse model can reduce to imitation (ACRO, Lemma B.1). If `sigreg + bc` matches `sigreg + idm` on the rotation probe, IDM's gain is not about linking two frames.
- Run name `cube-sigreg-bc-s0`.

## S2 · Persistence block (`streams.slow`)
- Reserve a fixed block of the note (default: the last 24 of 192 dims, 1/8 as in Slow SVReg, arXiv 2611.35007).
- Loss on that block only: variance-normalised slowness between consecutive real frames of a clip, e.g. `mean_d E[(z_{t+1,d} − z_{t,d})²] / Var_batch(z_d)`. Decide and justify whether the variance is detached; the block must not be able to win by shrinking or inflating its scale. SIGReg stays on the whole note.
- Pick one default weight by matching gradient norms to the prediction loss on a few real batches; document it. No sweep.
- Log per logged row: the slowness value, the block's mean variance and effective rank, and the same for the rest of the note.
- Tests: zero gradient outside the intended path; a synthetic case with one slow and one fast factor where the block ends up reading the slow one; block bounds respected.
- Works with `aux_loss=none` and `idm`. Run names `…-none-slow-s0`, `…-idm-slow-s0`.
- Not in S2: the gated residual predictor from that paper (it changes the predictor, and the paper says it is unstable alone on Cube).

## S3 · Progress block (`streams.prog`)
- A second fixed block (default 24 dims, not overlapping `slow`).
- Loss on that block only: temporal ranking from hindsight. For frames of one episode at times `i < j < k`, the block distance `d(i, k)` should exceed `d(i, j)` by a margin. Distances in the block only.
- The planner's goal is 25 env steps ahead (5 clip frames at frameskip 5) and a clip has 4 frames, so add one later frame of the same episode per clip (sampled up to about 10 clip frames ahead, clipped at the episode end) when the flag is on. It needs one more encoder pass on one frame; measure the cost.
- Known failure to watch and log: the ranking may be satisfied from arm pose alone. Nothing to fix in S3; the eval's per-block rotation probe will tell.
- Tests: gradient only through the block; a synthetic trajectory where a monotone factor exists and the block's distances become monotone in time; no effect when off; resume.
- Run names `…-none-prog-s0`, `…-idm-prog-s0`; both blocks on: `…-idm-slow-prog-s0`.

## Later, do not build yet
- S5 sleep phase (freeze encoder and projector, train the predictor on short open-loop dreams from a finished checkpoint, about 1 epoch, output a new run directory the eval can score).
- S6 gate (weight clips by the grounded heads' error; waits for the oracle arm's result).

## What the eval will measure (owned by the eval chat)
- Rotation readers on the whole note and on each block's index range; pose-aware planning success; drift in cm. Put the block ranges in the saved `config.yaml` so the eval can find them.
