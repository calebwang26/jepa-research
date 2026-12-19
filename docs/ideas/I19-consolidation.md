# I19 · Consolidation: imagine with a slow copy of the weights

**Source:** 🧠 complementary learning systems (a fast hippocampus, a slow neocortex) · **Targets:** dream drift · **Lit verdict:** Partly done: EMA weights are standard, and CLS + EMA copies exist for continual learning; imagining and planning with an EMA copy of a world model, and measuring its latent drift, was not found in a few searches · **Status:** built (2026-12-18), `consolidate.enabled`, rides along on other runs

## Why this idea

The measured problem: imagined rollouts drift. At k = 10 steps the imagined cube position wanders 1.47 cm from the model's own reading of the scene under plain SIGReg, and 2.43 cm with IDM (`pdrift/k10/pos_self_cm`, 3 seeds each). Sleep (I13 S5) and the rollout loss (`rollout.k`) attack it by *training* differently. This idea costs no training change at all.

The brain picture. Complementary learning systems theory says the brain keeps two learners:
- a **fast** one (hippocampus) that soaks up whatever happened recently, noise included;
- a **slow** one (neocortex) that only changes a little each time, so it ends up holding the smoothed, general version of what the fast one learned.

The planner's imagination is a long chain of predictions, each fed the one before. A predictor that has just been jolted by the last few hundred batches can be a little off in some direction, and in a chain such errors add up. A slow copy averages those jolts away.

The machine-learning version is old and well tested: keep a running average of the weights while training (an exponential moving average, EMA, also called Polyak averaging). Averages of weights along the training path tend to sit in flatter, wider valleys of the loss, which generalise better (SWA). What nobody seems to have measured is whether such an average **dreams more steadily** in a JEPA world model.

## The design

During training, after every optimizer step, a second copy of the whole model is nudged a little toward the fast one:

    slow ← decay · slow + (1 − decay) · fast

With `decay = 0.9999` the slow copy remembers roughly the last 1 / (1 − 0.9999) = 10,000 steps (a Cube run is 64,000). It never gets gradients and never affects training: the fast run is bit-for-bit the run without it (tested on CPU). At every epoch end the slow copy is written as its own run folder, so the eval scores fast and slow from **one** training run.

| Setting | Default | Why |
|---|---|---|
| `consolidate.enabled` | false | off = the trainer is untouched (tested) |
| `decay` | 0.9999 | **Not 0.999 as first proposed.** The learning rate follows a cosine down to 0. Over the last 1,000 steps of a 64k-step run it is below 0.1% of its peak, so the weights hardly move and a 1,000-step average would be almost exactly the fast model. A 10,000-step window covers the last ~16% of training, where the weights still move a little. |
| `start_frac` | 0.1 | the average starts at 10% of training from a copy of the fast weights (as SWA does), so the random start is not mixed in |
| `what` | all | `all`: every model parameter. `predictor`: everything except encoder and projector (see below). `both`: one model of each |
| `bn_every` | 10 | see "BatchNorm" below |

**All vs predictor-only.** Averaging the encoder changes the notes themselves, so the readers (probes) and the planner's goal distance change too. That is the natural "slow brain" version, but if planning improves we cannot tell whether the dreams or the notes did it. With `what=predictor` the encoder and projector stay the fast ones: the notes and readers are exactly the source run's (eval_summary checks this), and any change in drift or planning is the predictor side's. `both` writes the two side by side at almost no extra cost.

**Generic over features.** What gets averaged is the trained model's own parameter list, not a list of named parts. Any module a feature adds *inside the model* (a wrapped predictor, a gate, a small MLP) is averaged automatically. Loss-term heads (IDM's) are not part of the world model and are not saved, so they are not averaged. A feature that adds or replaces model modules *during* training is refused with a clear error, as is a model that cannot be copied.

**BatchNorm.** LeWM's projector and predictor head use BatchNorm (the ViT itself uses LayerNorm). Its stored running averages describe the activations of the weights that produced them, so the fast model's averages do not fit the slow weights. Every 10 steps each slow copy runs the current training batch through the trainer's own forward pass (so it works with `rollout.k`, streams and the rest), with no gradient, in eval mode except its own averaged BatchNorm layers. That refreshes its running averages with its own activations. Eval mode means no dropout and no random numbers, so the fast run is untouched.

## Where the models go, and how they get scored

- During training: `outputs/<run>/derived/<run>-cons/` (and `-conspred`) in the trainer's format: `config.yaml` (the source's, with `run_name` and a `consolidated` section), `checkpoints/weights_epoch_N.pt` + `config.json`, and `val.csv` (the slow copy's held-out prediction loss and effective rank per epoch, a cheap early look). It sits **inside** the run so the AWS `pull` brings it home with the run.
- At the end: `scripts/aws/train.sh finish` (which the watcher calls) writes the source's DONE, then copies each `derived/<run>-*` folder to `outputs/<run>-cons` and writes its DONE. Locally: `python -m jepa_research.consolidate export outputs/<run>` does the same, with DONE only if the source has one.
- The eval queue needs nothing new beyond the name in `runs.txt` (`cube-sigreg-idm-s0-cons`). `eval_run.py` reads it unchanged. Its name ends in `-cons`, not `-s<N>`, so it is not pooled as a seed. `eval_summary.py`'s derived-runs section shows it beside its source. For `-cons` (encoder averaged) the readers are shown as rows rather than checked for equality; `-conspred` must have the source's readers exactly.

## Cost

Measured per training step at full model size (ViT-tiny at 224 px, LeWM's predictor, IDM on):

| Setting | Seconds per step (3 repeats) | Overhead |
|---|---|---|
| off | 0.695, 0.668, 0.685 | – |
| `what=all` (default) | 0.716, 0.712, 0.702 | **+2.5 to +6.6%** |
| `what=both` | 0.736, 0.735, 0.728 | +6 to +10% |

Apple-silicon GPU (MPS), batch 16, fp32, on a shared and heavily loaded machine, so the spread is noise. Not yet measured on the A10G. On top of this, each kind adds one pass over the validation clips per epoch, the same size as the ordinary validation pass.

The per-step averaging is one fused `lerp` over ~18M numbers. The BatchNorm refresh (one extra no-gradient forward pass every 10 steps) and the extra validation pass per epoch account for the rest. Memory: one extra copy of the model per kind (~70 MB in fp32).

## What has to be true for it to count

Within the same run (same seed, so this is a paired comparison), the slow copy against the fast one:
1. **Drift down:** `pdrift/k10/pos_self_cm` lower for `-cons` (and/or `-conspred`) than for its source, on most seeds.
2. **Planning not worse:** pose-aware success at least the source's.
3. For `-cons`: readers not worse. Better dreams with worse notes is not a win.

Then the CLAUDE.md bar: mean ± 95% CI over ≥ 3 seeds before any claim.

## How it could fail

- **The schedule already averages.** A cosine schedule that ends at 0 is itself a kind of averaging, so the slow and fast models may be nearly the same. Then the honest answer is "nothing to gain with this schedule". The derived `val.csv` shows how far apart they are after each epoch, before any eval is spent.
- **Lag.** A 10,000-step memory includes weights from when the model was worse. If training is still improving fast at the end, the average is behind.
- **Mismatched parts (`predictor` mode).** The slow predictor was trained on the notes of slightly older encoders. Usually harmless because the encoder also barely moves at the end.
- **One related warning sign.** Bardhan et al. 2026 ablated an EMA of a robot world model's weights (EMA 0.9, inside RL fine-tuning) and saw no significant gain in rollout fidelity.

## Prior work (no novelty claim)

A ~15-minute check (WebSearch plus abstract pages). This is not the Phase 0 related-work check.

| Work | What it shows | Relation |
|---|---|---|
| SWA, Izmailov et al. 2018, [1803.05407](https://arxiv.org/abs/1803.05407) | Averaging points along the SGD path gives wider optima and better generalisation | the reason to expect a smoother model |
| Mean Teacher, Tarvainen & Valpola 2017, [1703.01780](https://arxiv.org/abs/1703.01780) | An EMA of weights as a better "teacher" | EMA weights are standard |
| Morales-Brotons et al. 2024, [2411.18704](https://arxiv.org/abs/2411.18704) | EMA of weights generalises better than the last iterate, needs less learning-rate decay, and helps robustness and calibration (classification only) | closest general study; nothing on dynamics models |
| Busbridge et al. 2023, [2307.13813](https://arxiv.org/abs/2307.13813) | How to scale EMA settings with batch size | background |
| DreamerV3, Hafner et al. 2023, [2301.04104](https://arxiv.org/abs/2301.04104) | EMA of the **critic** (decay 0.98), not of the world model | world models use EMA for targets, not for imagination |
| TD-MPC2, Hansen et al. 2023, [2310.16828](https://arxiv.org/abs/2310.16828) | EMA of the Q-functions for TD targets; encoder and dynamics not averaged | same |
| Bardhan et al. 2026, [2603.25685](https://arxiv.org/abs/2603.25685) | Stabilises multi-step robot world-model rollouts with RL post-training; an appendix ablation of a weight EMA (0.9) shows no significant gain | the closest hit, and a warning |
| CLS-ER, Arani et al. 2022, [2201.12604](https://arxiv.org/abs/2201.12604) | Complementary learning systems built as two EMA copies of a working model (continual-learning classification) | precedent for the CLS framing with EMA copies |
| McClelland, McNaughton & O'Reilly 1995 (Psych. Review, doi:10.1037/0033-295X.102.3.419); Kumaran, Hassabis & McClelland 2016 (Trends Cogn. Sci., doi:10.1016/j.tics.2016.05.004) | CLS theory | brain source. Abstract pages could not be opened, so they are cited for the framing only |

Verdict: EMA weights are routine, and the world-model papers checked use EMA for targets, not as the model that imagines. Planning with an EMA copy of a JEPA world model, and measuring its latent drift by horizon, was not found in a few searches. At most, what is ours is the measurement on LeWM/Cube, not the method.

## Log

- **2026-12-18:** built. `src/jepa_research/consolidate.py`, hooks in `train.py` (after each optimizer step, at epoch ends, in `resume.pt`), the copy-and-DONE step in `scripts/aws/train.sh finish`, `-cons`/`-conspred` in `eval_summary.py`'s derived runs. Tests: `tests/test_consolidate.py` (off = identical; the fast run is bit-identical when on, including with `rollout.k=3`, `ema_target` and `streams.slow`; EMA maths and start; BatchNorm refresh; derived folder loadable by the eval loader; export and `train.sh finish` DONE; mid-epoch resume exact; refusals). Decision: no arm of its own; it rides along on the next runs (ring, fovea, body-cgate).
