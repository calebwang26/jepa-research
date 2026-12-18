# Cost-weight test: does the progress block's gain flow through the planner's cost?

`scripts/diag/cost_weights_eval.py --lo 144 --hi 168`, code 351c90a, same 200 held-out rows (episode seeding, seed 42).
The planner's goal cost is a per-dim weighted squared distance between the last predicted note and the goal note.
Variants: base (all weights 1), mask (dims 144-168 weight 0), only (only dims 144-168), x2 / x4 (those dims up-weighted).
In idm-prog-s0 dims 144-168 are the progress block; in idm-s0 (control) they are ordinary dims.
Paired lines are won / lost episodes against the same run's base, two-sided sign test.

| run | variant | all | must-move | turn-needed | vs base all | vs base turn |
|---|---|---|---|---|---|---|
| idm-prog-s0 | base | 80.0 | 68.0 | 68.8 | | |
| idm-prog-s0 | mask | 77.5 | 64.0 | 56.3 | +4 / -9 (p 0.27) | +0 / -6 (p 0.03) |
| idm-prog-s0 | only | 79.0 | 66.4 | 68.8 | +11 / -13 | +6 / -6 |
| idm-prog-s0 | x2 | 78.5 | 65.6 | 62.5 | +2 / -5 | +0 / -3 |
| idm-prog-s0 | x4 | 79.5 | 67.2 | 68.8 | +6 / -7 | +3 / -3 |
| idm-s0 | base | 77.0 | 63.2 | 58.3 | | |
| idm-s0 | mask | 75.0 | 60.0 | 54.2 | +3 / -7 (p 0.34) | +0 / -2 |
| idm-s0 | only | 70.0 | 52.0 | 29.2 | +4 / -18 (p 0.004) | +1 / -15 (p 0.0005) |
| idm-s0 | x2 | 73.5 | 57.6 | 47.9 | +3 / -10 (p 0.09) | +0 / -5 |
| idm-s0 | x4 | 73.5 | 57.6 | 50.0 | +3 / -10 (p 0.09) | +1 / -5 |

Reading: masking the block loses every discordant turn-needed episode (6 of 6) where masking 24 ordinary dims loses 2;
the block alone plans about as well as the whole note, while 24 ordinary dims alone collapse on turning.
One seed: the mask line is being repeated on idm-prog-s1 and -s2.
