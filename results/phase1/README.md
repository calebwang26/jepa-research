# Phase 1 headroom checks on published LeWM models

Produced by `scripts/headroom_pretrained.py`. No training involved.

## Two-Room (`quentinll/lewm-tworooms`): healthy, no headroom

The scene contains only the agent (a red dot), the walls and the door. **The target is not drawn**; LeWM receives the goal as a separate image. So low scores for `pos_target` / `distance_to_target` are expected and say nothing about the model.

- **Agent position is fully in the note:** linear probe R² 0.996 / 0.985 (x / y). An untrained copy of the same network gets 0.83 / 0.85, so training adds real information on top of what the raw architecture keeps.
- **Agent velocity**, read from two consecutive notes: R² 0.93 / 0.81 (untrained: 0.27 / 0.37).
- **No collapse:** effective rank 115 of 192, zero dead slots. The spectrum has a plateau of ~95 strong directions, then a sharp drop.
- **Nothing wasted:** 98.6% of the note's variation is predictable from the agent's position alone (k-nearest-neighbours, held-out episodes). So the many active slots are all re-describing one thing, the agent's position. They are not tracking noise.
- **Layer under the note (CLS token):** rank 65 vs 115 for z, but the same probe scores and 99.2% explained by position. The projector spreads the same information over more directions. That's not hidden collapse.

**Verdict for Two-Room: NO-GO.** This world has one moving thing, so there's nothing small to lose and no long-range dependency. That fits Strohm et al. (2610.03137): LeWM's trouble shows up with several small objects and a mostly still frame. Two-Room stays useful as an easy control environment.
