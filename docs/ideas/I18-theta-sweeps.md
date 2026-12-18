# I18 · Theta sweeps: rehearse multi-step dreams while awake

**Source:** 🧠 hippocampal theta sequences · **Targets:** dream drift (the cost IDM pays) · **Lit verdict:** Partly done: multi-step open-loop latent losses are standard; not found inside a SIGReg-trained LeWM in a few searches · **Status:** already built on main as "dreaming while awake" (`rollout.k`, run suffix `-roll<k>`, PR #51); this file is the idea note and lit check only

## Why this idea

The measured problem (3 seeds, Cube, `results/phase3/README.md`):
- `sigreg + idm` plans far better than plain `sigreg` (turn-needed success about 61% vs 25%).
- But its dreams wander further: cube position read from the dreamed note is off by **2.43 cm** at k = 10 steps, vs **1.47 cm** for plain SIGReg (`pdrift/k10/pos_self_cm`). By our rule, "probes up but drift worse" is not a win.

Why drift happens: training only ever asks for **one** step, from **real** notes (teacher forcing). The planner instead feeds the predictor its **own** guesses, step after step. Small errors pile up, and training never showed the predictor its own mistakes.

## The brain framing

In every theta cycle (about 8 times a second) the hippocampus's place cells fire in a quick sequence that sweeps ahead along the path the animal is about to take. Then the real path arrives and can be compared with the sweep. So the brain rehearses multi-step predictions constantly while awake, not only in sleep (sleep replay is I10 / S5).

Translated: every training step, besides the usual one-step loss, let the predictor roll a few steps forward on its own guesses from the real history, and score each imagined note against the real encoded note at that step.

## Where it lives

This is what PR #51 merged as "dreaming while awake", so nothing new was built:
- **Code:** `src/jepa_research/train.py`, `_rollout_forward` (clips of `history_size + k` frames; the one-step loss on each of the k windows; the dream from `sleep.dream` with the planner's indexing; dream error at steps 2..k added at `rollout.weight`). Clip length: `data.build_data`. Tests: `tests/test_rollout.py`.
- **Config:** `rollout.k` (1 = off) and `rollout.weight` (0.5) in `configs/base.yaml`. SUR, evo and surprise weights are refused with k > 1.
- **Runs:** suffix `-roll<k>`, e.g. `cube-sigreg-idm-roll3-s0`. Rationale, weight and cost (1.58× per step at k = 3) are in the README decision log, 2026-12-18.

### One open variant worth a look later: fixed dream targets

In `-roll<k>` the dream loss treats its targets like LeWM's one-step loss: the gradient also flows into the **real future notes**. (LeWM does not stop gradient on its targets; SIGReg is what prevents collapse.) So the encoder has two ways to lower the dream error: the predictor imagines better (what we want), or the encoder makes the future easier to imagine, for example by blurring away what is hard to predict a few steps ahead, like the cube's rotation after a contact. That second route is partial collapse.

Intuition: a student graded on a 4-step forecast who is also allowed to edit the answer key. Stopping the gradient on the dream loss's targets fixes the answer key, while the encoder still learns through the 3 real starting notes.

A quick check before the build was stopped (scratch script, fresh weights, Two-Room, `sigreg + idm`, k = 4, encoder + projector gradient norm, median over 6 batches): one-step loss 0.180, dream loss 0.165, and dream loss with detached targets **0.0023**. At fresh weights, then, nearly all of the dream loss's pull on the encoder goes through the targets. Fresh weights only; a trained checkpoint may differ. If `-roll<k>` lowers drift but the rotation/position readers drop, this variant is the next thing to try. Step cost on CPU (same batches): k = 1 0.70 s, k = 4 1.29 s (1.84×); the detach costs nothing.

## Prior work (each arXiv abstract page opened on 2026-12-18)

- **PlaNet**, Hafner et al., [1811.04551](https://arxiv.org/abs/1811.04551), *Learning Latent Dynamics for Planning from Pixels*. "Latent overshooting": open-loop multi-step priors pulled towards the posteriors, with gradients of the posteriors stopped for distances d > 1. The one-step term trains the encoder and the multi-step targets don't: the same split as the fixed-target variant above, in a variational world model.
- **TD-MPC2**, Hansen et al., [2310.16828](https://arxiv.org/abs/2310.16828), *TD-MPC2: Scalable, Robust World Models for Continuous Control*. A multi-step recurrent latent consistency loss against stop-gradient targets. Earlier **TD-MPC**, Hansen et al., [2203.04955](https://arxiv.org/abs/2203.04955), does the same with an EMA target encoder.
- **SPR**, Schwarzer et al., [2007.05929](https://arxiv.org/abs/2007.05929), *Data-Efficient Reinforcement Learning with Self-Predictive Representations*. Multi-step latent predictions against an EMA target encoder.
- **V-JEPA 2**, Assran et al., [2506.09985](https://arxiv.org/abs/2506.09985). V-JEPA 2-AC trains with teacher forcing plus a 2-step rollout loss, with the encoder frozen (so its targets are fixed).
- **DINO-WM**, Zhou et al., [2411.04983](https://arxiv.org/abs/2411.04983). Teacher forcing only, with a frozen DINOv2 encoder.
- **PLDM**, Sobal et al., [2502.14819](https://arxiv.org/abs/2502.14819), *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models*. An end-to-end JEPA with a fully open-loop multi-step loss under VICReg-style terms, and the closest neighbour. The paper does not say whether its targets are detached; the code would settle it.
- **Drift-JEPA**, Yin et al., [2612.22331](https://arxiv.org/abs/2612.22331). Targets the same train/plan mismatch with a drift experience pool, a drift-risk estimator and "recovery training". Read at abstract level only.
- On why stop-gradient works in self-predictive learning: Ni et al., [2401.08898](https://arxiv.org/abs/2401.08898), *Bridging State and History Representations: Understanding Self-Predictive RL*.

**Verdict: Partly done.** Multi-step open-loop latent losses are standard, often against stop-gradient or EMA targets, and PlaNet has the one-step/multi-step gradient split. A few searches did not find this inside a SIGReg-regularised LeWM, nor a comparison of detached vs non-detached dream targets measured by planning, readers and drift-by-horizon on Cube. This is not a novelty claim: the Phase 0 related-work check would need Drift-JEPA's and PLDM's full texts first.
