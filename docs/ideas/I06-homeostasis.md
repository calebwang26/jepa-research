# I06 · Homeostatic / BCM sliding threshold per slot

**Source:** 🧠 homeostatic plasticity: each neuron keeps its activity near a set point; the BCM rule raises a busy neuron's threshold and lowers a quiet one's · **Targets:** partial collapse · **Lit verdict:** Mostly covered · **Status:** folded into SUR's framing

## Note
The principle is already in the field. VICReg's variance hinge is homeostasis on each slot's spread, and **SUR is a homeostatic rule on each slot's *usefulness***. Its floor `m` is the set point; its λ is the slow controller. That's a useful way to *explain* SUR. The untried piece is BCM-style **competition**: a slot that's been carrying a lot gets a higher bar, so information spreads across slots. Worth a mention as a SUR variant, not as a separate project.

## Lit check (2026-12-17)
- [Hebbian + predictive plasticity (LPL)](https://www.biorxiv.org/content/10.1101/2022.03.17.484712v3.full): ties dimensional collapse to the lack of homeostatic forces.
- [Homeostatic learning for ANNs](https://cogsci.fmph.uniba.sk/~rebrova/files/malinovska-jakubove-kuz2025.pdf).
- A BCM sliding threshold as an SSL anti-collapse regularizer: not found.
