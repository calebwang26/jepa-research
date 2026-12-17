# I02 · Learn harder from *real* surprise

**Source:** 🧠 neuromodulation: dopamine / norepinephrine raise plasticity at surprising events · **Targets:** partial collapse, grounding · **Lit verdict:** Partly done · **Status:** 🔧 built as an off-by-default switch (`surprise.enabled`), CPU-tested; awaiting a GPU arm

## Intuition
You remember the moment the glass slipped, not the 10,000 uneventful seconds before it. In Cube, most frames show only the arm moving; the moments where the cube actually moves are rare. They're exactly what the encoder learns to ignore. So weight each training clip by **how much really changed in the world**.

The key: measure "surprise" from **reality**, not from the model's own error. Existing methods use the model's own error, which is self-grading again: a model that ignores the cube is never surprised by the cube.

## Mechanism sketch
- Score each clip by real change. Options:
  - pixel change outside the arm region;
  - the privileged object state from the simulator, used only to *weight*, never as an input or target.
- Turn the score into a sampling weight or a per-clip loss weight, with a cap so rare events don't dominate.

## Lit check (2026-12-17)
- [Curious Replay](https://arxiv.org/abs/2306.15934) (ICML 2023): prioritizes world-model training by the model's **own** loss + a visit count. Big gains on Crafter. It's self-graded: it can't upweight what the model doesn't see.
- [NeMo-WM](https://nemo-wm.com/): gates a JEPA auxiliary loss on surprise. Vendor page, not peer-reviewed.
- Weighting JEPA training by externally measured change: not found.

## How it could fail
- The pixel-change score may be dominated by the arm. The privileged-state score is clean but uses simulator info (fine for a study; less so for real robots).
- Upweighting rare clips changes the effective data distribution. The planner may then mispredict ordinary motion.

## Connections
- [I07](I07-look-where-you-act.md) uses the same "where did reality change" signal to decide *where to look*.
- An alternative to [I03](I03-sensor-grounding.md)'s heads: it grounds *what to learn from*, not *what to predict*.

## Implementation (2026-12-17, `src/jepa_research/surprise.py`)
- **Score.** Per env step, the change in the cube's real pose (`privileged_block_0_pos`, `_quat`). Each column is scaled by the spread of its per-step changes, so position and rotation are comparable. Quaternion sign flips don't count; neither do jumps across episode boundaries. A clip's score is the summed change over the 20 env steps it spans.
- **Weight.** `1 + boost * min(score / q90, 1)`: static clips weigh 1, eventful clips weigh up to 1 + boost (default 4).
- **Where it applies.** Only the prediction loss, with weights renormalized to mean 1 per batch, so the lr scale is unchanged. SIGReg and other terms stay unweighted. `pred_loss` is still logged unweighted, so every arm reports the same metric.
- **State columns** are used for the weights only, never as input or target. This is the clean, upper-bound version. A deployable version would need a non-privileged change signal, e.g. pixel change away from the arm.
- **Run it:** `configs/cube.yaml surprise.enabled=true` (run name gets `-rs`).
- **Watch the startup line** `[surprise] … % with any change`. If the cube moves in most clips (expert data picks it up a lot), the reweighting has little to work with.

## Pre-check on the real Cube file (2026-12-17)
Run by the master chat on a training box with `cube_change_check.py`, which reads only the cube's pose columns.
- **Volume:** 1,820,000 clips.
- **Path length per clip:** q50 7.4 cm, q90 35 cm. The cube moves > 1 cm in **61.6%** of clips. Expert data handles the cube most of the time.
- **Rotation per clip:** q50 4.6°, q90 17.2°, q99 67°. It turns > 20° in only **8.2%** of clips.
- **Position + rotation weights:** about 26% of clips stay at weight 1, but the moving clips are barely told apart (the top 10% hold only 20% of the weight). The expected effect is small.

**Decision:** for Cube, weight by **rotation only** (`surprise.columns: [privileged_block_0_quat]`). Rotation is the rare event, and it's exactly what LeWM drops: Phase 1 found rotation-needing goals fail most often. The position + rotation version remains available as a config option.
