# I15 · Compass ring: store the cube's angle on a circle and update it by turning

**Source:** 🧠 head-direction cells (a ring of neurons holds which way you face; angular velocity turns it; landmarks correct it) · **Targets:** partial collapse of rotation (cube yaw) · **Lit verdict:** Partly done: each ancestor exists (learned rotations in latents, rotation-based JEPA predictors, path-integrating RNNs); this combination not found in a few searches (no claim that it is new) · **Status:** built (2026-12-18), `streams.ring.enabled`, off by default; no GPU runs yet

## Why this idea

Our Cube numbers (2026-12-18, decision log):
- **Plain SIGReg LeWM does not encode the cube's yaw.** Linear probe R² for yaw is −0.14 (worse than guessing the average), and only 25% of the episodes that need a turn end turned.
- **SIGReg + IDM does** (R² 0.65, 61% turn success), but its dreams drift about twice as far.

Why a plain JEPA struggles with angles: an angle is a point on a circle, and 359° sits next to 0°. A note made of independent numbers that are each pushed to look Gaussian (SIGReg) has no natural place for "a quantity that wraps around". The cube is small, and its turn changes few pixels, so the easiest way to lower the loss is to ignore it.

How the brain solves it: **head-direction cells** form a ring. Activity sits at one spot on the ring (your heading). When you turn, the spot is moved along the ring by your angular velocity (path integration). Landmarks you see correct the drift.

## The design

A small block of the note becomes the ring. Everything else in LeWM is unchanged.

**1. Phase pairs in the note.** The block (`streams.ring.range`, default `[-64, -48]` = dims 128–143 of 192, so 16 dims) is read as K = 8 pairs. Right after the projector each pair (x, y) is scaled to length 1. A pair on the unit circle holds exactly one thing: an angle. Because this happens inside `model.encode`, the planner and the probes see it like any other part of the note.

**2. Path integration instead of free guessing.** LeWM's predictor still guesses all 192 numbers, but its guess for the ring dims is thrown away. The next ring is the current ring *turned*:

```
next pair k = R(theta_k) · current pair k          R = 2×2 rotation
theta       = pi · tanh( MLP([action embedding, W·z]) )   one angle per pair
```

- **Intuition:** the model may not *invent* the next angle; it can only say "turn by this much". So whatever the ring holds has to behave like an angle that actions change smoothly.
- **The turning angle depends on the scene, not only the action.** The cube only turns when the gripper touches it, so theta sees the step's action embedding (the frameskip-5 action block LeWM's predictor gets) and W·z, a 16-number linear view of the current note (`note_view: 16`; `0` = action only).
- **Small on purpose.** The theta MLP has 64 hidden units (`hidden: 64`). A large one could act as a second predictor and learn any ring-to-ring map. Inputs are low-dimensional for the same reason.
- **Starts at "don't turn".** The MLP's last layer is zero at the start, so theta = 0 and the ring begins as "keep the angle you had". It learns to turn from the prediction error.
- **One angle per pair.** Each pair can learn its own speed (e.g. 1×, 4× the cube's turn). BRo-JEPA reported that harmonics act as separate local minima, so we don't tie them.
- **Bounded.** |theta| ≤ π per model step (5 env steps).

The ordinary prediction loss on the ring dims (predicted vs encoded next ring) trains the encoder (what the ring holds) and the theta MLP (how it turns) together. No yaw labels are used anywhere.

**3. Its own anti-collapse.** SIGReg asks every direction of the note to look like a standard Gaussian. Points on a circle can't, so the ring is taken out of SIGReg (and VICReg); SIGReg runs on the other 176 dims. The ring gets a circular version instead: over the batch, each pair's angles should cover the circle evenly.

```
m1 = batch mean of (cos φ, sin φ)        0 when angles are spread out, 1 when all the same
m2 = batch mean of (cos 2φ, sin 2φ)      also rules out two opposite clumps
loss = 0.1 · mean over frames and pairs of (|m1|² + |m2|²)
```

`|m1|` is the "mean resultant length" of circular statistics. Weight 0.1 (`uniform_weight`) is ours, small, not swept.

**4. Cube symmetry.** A cube looks the same every 90°, so the image fixes yaw only mod 90°. The ring can learn 4·yaw by itself (a pair that turns 4× as fast), so no symmetry flag. Our yaw probes already use sin/cos(4ψ) (`cube_yaw_cos4x`, `cube_yaw_sin4x` in `evaluation.probe_targets`).

**5. Optional sparsity.** `sparse_weight` (default 0) adds a penalty on mean |theta|, so each step turns few pairs. Quessard et al. and the Homomorphism AutoEncoder needed such a term. Off until the plain version is scored.

## How to run

| Run | Overrides on top of `configs/cube.yaml` |
|---|---|
| `cube-sigreg-none-ring-s0` | `streams.ring.enabled=true` |
| `cube-sigreg-idm-ring-s0` | `streams.ring.enabled=true aux_loss=idm` |

Comparisons: `cube-sigreg-none-s*` and `cube-sigreg-idm-s*`.

## Cost

No measurable change in step time. CPU benchmark (Apple M1 Pro, 8 threads, shared machine at load ~25, so ±10% noise): full-size ViT-tiny encoder at 224 px, smoke-size predictor, batches of 8 fake clips, `sigreg + idm`, 3 timed steps per arm, arms interleaved twice. Off: 2.96 and 3.27 s/step; ring: 2.76 and 3.13 s/step. The ring adds a 64-wide MLP, a 16-number linear view and a few rotations per step, which is tiny next to the encoder.

## What gets logged (train.csv / val.csv, prefix `ring/`)

| Key | Reads | Healthy |
|---|---|---|
| `resultant`, `resultant2` | mean \|m1\|, \|m2\| over pairs | near 0 (about 1/√B for random angles); 1 = collapsed ring |
| `theta_abs` | mean \|theta\| in radians | above 0 and not pinned at π |
| `theta_zero_frac` | share of angles below 0.01 rad | **near 1 = the trivial solution**: a ring that never turns (see failures) |
| `pair_copy` | how much pairs copy each other (0 independent, 1 copies) | below 1 |
| `ring_mse`, `rest_mse` | prediction error on ring dims vs the rest | ring falls over training |
| `norm_err` | max \|\|pair\| − 1\| | ~0 |
| `eff_rank`, `rest_eff_rank` | effective rank of the block and the rest (logged rows) | |

## Eval

- **Nothing new needed.** The saved `config.yaml` has `streams.ring.range` as explicit `[lo, hi]` and `enabled: true`, so `evaluation.stream_blocks` picks the block up and `block_probes` fits readers on the ring alone (`probe_block/ring/...`) and on the rest (`probe_block/ring_rest/...`).
- **Loading.** `checkpoints/config.json` names `_target_: jepa_research.ring.RingJEPA` plus the `ring_*` arguments. `stable_worldmodel`'s `load_pretrained` (the CEM planner, `cube_planning.run_planning`), `evaluation.load_model`, `export_weights` and sleep all rebuild the ring model through hydra. The box only needs a checkout that contains `src/jepa_research/ring.py` (true after merge).
- **The planner uses the ring dynamics.** `JEPA.rollout` calls `self.encode` and `self.predict`, which RingJEPA overrides. Tested: a reloaded checkpoint's imagined ring stays on the unit circle and equals the previous ring turned by theta.
- The planner's goal cost is the plain squared distance over all 192 dims. The ring's 16 dims (each coordinate within [−1, 1]) count like any other.

## What has to be true for it to count

Against `sigreg` and `sigreg + idm`, mean ± 95% CI over ≥ 3 seeds:
1. **Cube yaw readable** (sin/cos 4ψ), from the whole note and from the ring alone.
2. **Turn success up** (pose-aware planning success), position success not down.
3. **Dreams not worse** (`pos_self_cm` at k = 10 at or below about 2.4 cm).

## How it could fail

- **The ring never turns** (theta ≡ 0, a constant ring per clip). Uniformity across the batch rules out one angle for every clip, but a ring holding something static (episode identity, lighting) and never turning satisfies everything. `ring/theta_zero_frac` near 1 is the sign.
- **The ring locks onto gripper yaw, not cube yaw.** The gripper turns on every action, the cube rarely, so the gripper is the easier angle. The per-block readers score both (`gripper_yaw_cos2x/sin2x` and `cube_yaw_cos4x/sin4x` are in the rotation targets), so the eval will show which.
- **The theta MLP becomes a free predictor.** It sees a view of the note, so it could learn "turn to wherever the next frame is" from things other than the action. Kept small (64 hidden, 16-number view) to limit this; `note_view=0` is the action-only control.
- **Pairs copy each other.** Nothing penalises it; `ring/pair_copy` shows it.
- **Combinations:** SUR and evo are refused with the ring (clear error at config load), as are an odd-sized range and a range overlapping another enabled block. `rollout.k > 1` is supported: its dream (`sleep.dream`) calls `model.predict`, so the dream loss runs the ring dynamics (tested). `ema_target` runs (EMA targets get the same unit pairs) but was only smoke-tested.

## Code

- `src/jepa_research/ring.py`: `RingJEPA` (LeWM's JEPA with `encode` and `predict` overridden), `ThetaNet`.
- `src/jepa_research/regularizers/ring.py`: unit-circle math, `RingTerm` (uniformity + logs), config checks, the model-config keys.
- `lewm.model_config` switches `_target_` when the ring is on; `anti_collapse.py` leaves the ring out of SIGReg / VICReg and normalises EMA targets; `streams.py` handles the range, overlap check and `-ring` suffix.
- Tests: `tests/test_ring.py` (off = identical losses and model config; unit pairs; theta = 0 keeps the ring; gradient reaches the theta MLP and the encoder; SIGReg skips the ring; run names and refusals; per-block reader range; save → `load_pretrained` → same prediction and ring-dynamics rollout).

## Prior work

Lit check by the lead (2026-12-18; all IDs verified). **Verdict: partly done; this combination not found in a few searches.** No claim that it is new.

Ancestors:
- Quessard et al., [2002.06991](https://arxiv.org/abs/2002.06991): discrete actions as learned SO(n) rotations of the latent.
- Homomorphism AutoEncoder, [2207.12067](https://arxiv.org/abs/2207.12067).
- BRo-JEPA, [2606.01372](https://arxiv.org/abs/2606.01372): a JEPA predictor that rotates every 2-d plane by k·θ. It covers the whole latent, and its angles depend only on the action.
- [2606.03003](https://arxiv.org/abs/2606.03003): an equivariant JEPA world model with a hand-fixed group, plus planning.
- Park et al., [2204.11371](https://arxiv.org/abs/2204.11371): their baseline ignored the teapot's yaw, the same failure we see on the cube.
- Miyato et al., [2210.05972](https://arxiv.org/abs/2210.05972); Neural Fourier Transform, [2305.18484](https://arxiv.org/abs/2305.18484).
- van der Pol et al., [2002.11963](https://arxiv.org/abs/2002.11963).
- seq-JEPA, [2505.03176](https://arxiv.org/abs/2505.03176).
- Path integration: Cueva et al., [1912.10189](https://arxiv.org/abs/1912.10189); Gao et al., [1810.05597](https://arxiv.org/abs/1810.05597).
- Ring attractors in RL, [2410.03119](https://arxiv.org/abs/2410.03119).

What differs here (the combination, not found in a few searches):
- a hybrid JEPA latent: the free part under SIGReg plus a small S¹ block;
- a **state-dependent** angle θ(a, z), for rotation that happens only on contact;
- a circular-uniformity regulariser;
- no labels;
- CEM planning on OGBench Cube.

TODO (lead): re-check before any claim outside the repo.
