# I03 · Predict real sensors (actions, proprio, physics)

**Source:** 🧠 touch and body sense ground vision · **Targets:** grounding · **Lit verdict:** **Done** · **Status:** skip; IDM is already our baseline

## Lit check (2026-12-17)
Crowded:
- [Strohm et al. IDM](https://arxiv.org/pdf/2610.03137): our baseline.
- [AVL-JEPA](https://arxiv.org/html/2610.03587v1): action as anchor.
- [Spectral-Target JEPA](https://arxiv.org/pdf/2609.04264): a head recovering physical quantities.
- [IDM for unstable modes](https://arxiv.org/pdf/2610.07540).

## The shared weakness (where to go differently)
Each head keeps only what *it* asks about: actions, or named physical quantities. Information no head asks about (a memory cue, an unlabeled object property) still gets dropped. Directions that don't need a named target: [I01](I01-neurogenesis.md), [I02](I02-reality-surprise.md), [I07](I07-look-where-you-act.md), and SUR itself.
