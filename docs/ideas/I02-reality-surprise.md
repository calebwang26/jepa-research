# I02 · Learn harder from *real* surprise

**Source:** 🧠 neuromodulation: dopamine / norepinephrine raise plasticity at surprising events · **Targets:** partial collapse, grounding · **Lit verdict:** Partly done · **Status:** ⭐ candidate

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
