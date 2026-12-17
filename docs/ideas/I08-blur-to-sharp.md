# I08 · Blur-to-sharp developmental curriculum

**Source:** 🧠 infants see blurry, low-contrast images that sharpen over months · **Targets:** partial collapse · **Lit verdict:** Partly done · **Status:** candidate, best paired with [I01](I01-neurogenesis.md)

## Intuition
Babies start with very poor acuity, and the coarse-to-fine order seems to *help*: models trained blurry-first become more shape-based and robust. For us, the twist is **growth**: start blurry with the coarse layout learned in few slots, then, as images sharpen and small details (the cube's edges) become visible, *recycle or add slots* ([I01](I01-neurogenesis.md)) so the new detail has somewhere to go. This is the cortex developing alongside the senses.

## Lit check (2026-12-17)
- [CATDiet / "Learning to See Through a Baby's Eyes"](https://arxiv.org/abs/2511.14440) (CVPR 2026): grayscale-to-color and blur-to-sharp curricula for SSL video models.
- [Curriculum Learning with Infant Egocentric Videos](https://mlanthology.org/neurips/2023/sheybani2023neurips-curriculum/) (NeurIPS 2023).
- Not found for action-conditioned world models / planning, or combined with slot growth.

## How it could fail
- The blurry phase may teach the encoder that small things don't matter, which is the very bias we want to break. The slot-recycling step is what's meant to undo that.
