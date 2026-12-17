# I09 · Ground the model on real planning success

**Source:** 🔧 RLVR (LLMs trained with *verifiable* rewards, e.g. a correct math answer) + evolution strategies · **Targets:** grounding · **Lit verdict:** Partly done · **Status:** parked (GPU-expensive)

## Intuition
This is the most direct answer to "the model grades itself". After normal training, let the model plan in the **real simulator** and reward it only when the cube really reaches the goal. That's a verifiable, external, objective signal, like a math answer checked by a calculator. The planner isn't differentiable, so we use RL-style or evolution-style updates: try small weight perturbations and keep the ones that plan better. That's Caleb's evolution idea, used as the optimizer.

## Lit check (2026-12-17)
- [RLVR-World](https://arxiv.org/abs/2505.13934) (NeurIPS 2025): post-trains *generative* world models with verifiable rewards on decoded predictions. Not JEPA latents, and the reward is prediction quality, not task success.
- [SE-JEPA](https://arxiv.org/pdf/2611.39434) and [JEPA-TTT](https://arxiv.org/pdf/2610.00722): adapt JEPA world models across deployment episodes / at test time.
- [Skill-JEPA](https://arxiv.org/pdf/2611.26825): "accuracy on training data does not predict planning success; accuracy on states the planner reaches does". That's the objective-mismatch problem, and a reason this idea could matter.
- Evolution strategies or RL on a JEPA world model with real planning success as the reward: not found.

## How it could fail
- **Expense:** every fitness evaluation is many simulator episodes. Our Cube eval takes minutes per 50 episodes.
- **Overfitting:** success on one task could cost generality, the opposite of what we want. Mitigation: perturb only a small adapter (e.g. LoRA on the predictor), and keep the JEPA loss as an anchor.
