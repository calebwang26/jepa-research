# JEPA Research: Experiment brief — Slot-Usefulness Regularization (SUR)

> **For Claude Code.** Read this whole file before doing anything. Start in **plan mode**: propose a plan for Phase 0 & Phase 1, and wait for Caleb's approval before writing code.

This is a standalone research repo about **collapse & lossy representations in JEPA-style world models**. It is unrelated to any other project.

---

## 0. How to work with Caleb

- Caleb is a freshman who is newer to ML & is learning as he goes. **Explain the *why* behind every step** in plain language, with a short intuition before any math.
- **Plan first, then code.** For each phase: propose the plan, list the files you'll touch, and wait for a yes.
- **Small, reviewable changes.** One idea per branch/PR. Caleb reads every diff.
- When you're unsure about a fact (an API, a paper's claim, a link), say so & check instead of guessing.
- Keep a running **decision log** at the bottom of `README.md`.

---

## 1. Repo setup

Fresh repo: `jepa-research`. Proposed layout (adjust after reading the base code):

```
jepa-research/
  README.md                 # what this is + decision log
  CLAUDE.md                 # short version of this brief for future sessions
  docs/brief.md             # this file
  third_party/              # base codebase, pinned (submodule or vendored copy with license)
  src/jepa_research/
    envs/                   # env wrappers, incl. the long-horizon memory task
    regularizers/           # none / ema_target / vicreg / sigreg / sur
    metrics/                # effective rank, probes, drift
    train.py                # one entry point, config-driven
  configs/                  # one YAML per experiment setting
  scripts/sweep.py          # runs every config × seed, builds the comparison table
  results/                  # tables & plots (gitignored raw logs)
```

Use PyTorch. Keep runs small: **minutes per run on one GPU (or CPU), not hours.**

---

## 2. The problem in plain words

A JEPA world model turns each observation into a **summary** (a vector of numbers, its "slots") and learns to predict future summaries. Because the same system writes both the prediction & the target, it can cheat:

| Name | What goes wrong | Current status |
|---|---|---|
| **P1 Total collapse** | Every input gets the same summary; prediction is trivially "perfect" | Largely handled by SIGReg (LeJEPA) |
| **P2 Partial (dimensional) collapse** | Some slots are dead or copies of others | Mostly handled by SIGReg; can still sneak in |
| **P3 Lossy** | Slots are spread out but track useless stuff & drop small important details | **Open problem** |
| **P4 Hidden collapse** | Looks healthy where measured, but collapsed in another layer or within a subgroup of inputs | Known failure mode of rank-based checks |

---

## 3. The idea (SUR) in one paragraph

Train with an extra rule: **every slot must measurably affect the predicted future, but no slot may make the dream unstable.** We nudge each slot by a realistic amount, measure how much the imagined future changes, and penalize slots whose effect is below a floor (dead weight) or whose effect grows along the dream (jitter). SIGReg makes slots *spread out*; SUR makes them *useful*.

Honesty note: the building blocks exist (Jacobian regularization, Dreamer's free bits, Lagrange auto-tuning, perturbation diagnostics like DALI). The combination as a training loss is, as far as a quick search found, untested. Do a proper related-work check in Phase 0 before claiming novelty anywhere.

---

## 4. Phases (in order)

### Phase 0: Base code, environments, related work (no new methods yet)
1. **Pick the base codebase.** First choice: **LeWorldModel (LeWM)**, a small JEPA world model trained end-to-end with a Gaussian (SIGReg-style) regularizer that fits on one GPU. Fallback: the official **LeJEPA** code plus a small action-conditioned predictor we write. Read the base, then write a 1-page explanation for Caleb of: the encoder, the predictor (and whether it keeps memory/context across steps), the regularizer, how planning/control works, and where the latent the planner uses lives.
2. **Pick environments** (confirm with Caleb):
   - 1–2 **small tasks the base already supports** (fast, so baselines match published code).
   - 1 **long-horizon memory task** we add: a cue shown only at the start decides what matters much later (e.g., a T-maze / "remember the color" task: a colored signal at step 0 decides which goal is correct ~50–100 steps later). This is the main test of long-horizon info retention.
   - Optional "boring data" variant: a task where an important variable rarely changes.
3. **Related-work check** (30–60 min): search for (a) Jacobian/sensitivity-based *training* losses that enforce a minimum per-dimension effect, (b) intrinsic rewards targeting representation rank, (c) dormant-unit resets in world models. Summarize hits in the README. If something already does SUR, stop & tell Caleb.
4. Set up config-driven training, logging (CSV + matplotlib is fine, or wandb if Caleb wants), and seeds.

### Phase 1: Headroom check (GO / NO-GO gate, ~1 day)
Goal: find out whether there's anything to fix before building SUR.

1. Train the base model as-is on the chosen tasks.
2. Implement the **metrics** (Section 6).
3. Probes on the latent the planner uses:
   - positions & velocities of task-relevant objects
   - any small or rarely-changing variable that matters for the task
   - **long-horizon probe**: on the memory task, predict the start cue from the latent at step t+50 / t+100
4. Report to Caleb with a clear recommendation:
   - **GO** if probes fail meaningfully (especially the long-horizon probe) or effective rank is clearly below the latent size.
   - **NO-GO** if probes pass & rank is healthy. Then write it up as a short finding and propose a harder setting (more distractors, pixels, longer horizons) before building SUR.

### Phase 2: Baselines behind a config switch
One config option `anti_collapse`:
- `none`: no protection (must be shown to collapse, or at least degrade)
- `ema_target`: slow-moving target encoder + stop-gradient
- `vicreg`: variance/covariance penalty
- `sigreg`: SIGReg (from the official LeJEPA code, cited). **This is the bar to beat.**

Run each with **≥3 seeds**. Confirm `none` collapses (rank drops). If we can't make it collapse, tell Caleb; that changes the story.

### Phase 3: SUR core (short horizon)
Implement Section 5.1–5.5 as `sur.enabled=true`, stacked on `sigreg`. One branch, read every diff.

### Phase 4: SUR long-horizon extensions
Each behind its own flag (Section 5.6): max over horizons, value/cost shortcut, memory persistence, hindsight check.

### Phase 5: Sweep & comparison table
`scripts/sweep.py` runs every config × seeds and produces **one comparison table + plots** (Section 7). That table is the answer.

---

## 5. SUR math spec

Notation:
- `z ∈ R^d`: the latent being tested (the one the predictor/planner uses).
- `F_k(z)`: what the dream predicts `k` steps ahead. Default: the predicted future embedding. If the base has decodable quantities (probe targets, reward, cost-to-goal), also allow those. Configurable list.
- `σ_i`: std of slot `i` across the current batch. **Computed, stop-gradient. Not learned.**

### 5.1 Per-slot effect ("weight × activation")
```
J_k = ∂F_k / ∂z                         # local "weight matrix" of the dream
r_i(k) = ‖J_k[:, i]‖ · σ_i / std(F_k)    # unitless: moving slot i by a typical amount
                                         # shifts the predicted future by r_i of its normal spread
```
- Compute columns with forward-mode autodiff (`torch.func.jvp`) along direction `e_i`. Don't build the full Jacobian.
- **Cost control:** each batch, sample a random subset of slots (e.g., 8–16) instead of all `d`.
- Sanity check: every N steps, actually run the nudged dream (`z + σ_i e_i`) and compare against the JVP estimate. Log the gap.

### 5.2 Floor & ceiling (hinge penalties, like a ReLU with a bias)
```
r_i     = max_k r_i(k)                       # passes if it matters at ANY horizon
L_floor = Σ_i max(0, m − r_i)²               # no dead weight
g_i     = r_i(k_max) / (r_i(1) + ε)          # does the effect grow along the dream?
L_grow  = Σ_i max(0, g_i − g_max)²           # no snowballing (jitter)
```
**Persistence is allowed; amplification is not.** An effect that stays the same size for many steps is what memory should look like. Only growth is penalized. Don't "fix" this later.

Analogy already used with Caleb: Dreamer's **free bits** is a floor written the same way.

### 5.3 Full loss
```
L = L_pred (base JEPA prediction loss) + λ_S · SIGReg + λ_f · L_floor + λ_c · L_grow
```

### 5.4 Knobs that tune themselves (Lagrange multipliers)
Treat floor & growth as constraints. Each λ gets gradient *ascent*:
```
λ_f ← max(0, λ_f + η · mean_violation_floor)
λ_c ← max(0, λ_c + η · mean_violation_grow)
```
Same pattern as SAC's automatic temperature & GECO. Log λ over time.

### 5.5 Thresholds are MEASURED, never learned
If the model can move its own thresholds, it sets `m = 0` (the same cheat as collapse). So:
- **`g_max` from the real environment:** perturb the *real* simulator state slightly (set/clone state, add small noise), run the real dynamics, and measure how fast real trajectories diverge over `k_max` steps. Rule: **the dream may not be more chaotic than reality.** First check the env supports setting state cleanly; if not, report & propose an alternative.
- **`m` from noise:** `m = (model's own prediction error at horizon k) / std(F_k)`. A slot effect smaller than the model's error bars is indistinguishable from noise. Recompute periodically.

### 5.6 Long-horizon extensions (Phase 4)
1. **Max over horizons {1, 5, 15}**: already in 5.2.
2. **Value/cost shortcut** (only if the base has a value function or planning cost): `r_i^V = |∂V/∂z_i| · σ_i / std(V)`. A slot passes the floor if `r_i` OR `r_i^V` clears it. Caveat: only captures what the value/cost cares about & trusts it.
3. **Memory persistence**: if the predictor keeps a memory or context (recurrent state, or a window of past embeddings), measure the nudge's effect on that memory at `t+k`. A slot whose nudge persists in memory passes.
4. **Hindsight check (eval-time, real data)**: does slot `i` at step `t` help a probe predict real events at `t+100`? Periodic, no gradient. This is the gold-standard check because real data doesn't drift.

---

## 6. Metrics (build in Phase 1, reuse everywhere)

| Metric | What it tells us | How |
|---|---|---|
| **Effective rank** | How many slots actually vary (P1/P2) | `exp(entropy(normalized singular values))` of the batch latent matrix, on the latent the planner uses, and on earlier layers too (P4) |
| **Dead-slot count** | Slots with ~zero variance | count `σ_i < threshold` |
| **Linear probes** | Is the info there? (P3; per subgroup for P4) | Frozen latent → linear/logistic model, held-out R² / accuracy |
| **Long-horizon probe** | Does early info survive? | Memory task: latent at t+50/t+100 → start cue |
| **Dream drift** | Are dreams jittery? | Start dream & real env from the same state, run k steps, compare (via probes) vs k |
| **Task success** | Does any of this help control/planning? | Base codebase's own planning eval |
| **Wall-clock & GPU memory** | Cost of the method | per training step |

---

## 7. What counts as success

SUR "works" if, compared with `sigreg` alone, across ≥3 seeds:
1. Probes improve (especially the long-horizon probe), **and**
2. Effective rank stays high / dead slots go down, **and**
3. **Dream drift does not get worse**, **and**
4. Task success does not drop, **and**
5. Training cost is ≤ ~2× (report it either way).

If probes improve but drift gets worse, SUR has **not** won. Say so plainly.

Report mean ± 95% CI over seeds.

---

## 8. Risks & fallbacks

| Risk | Symptom | Fallback |
|---|---|---|
| Floor makes dreams jittery | Drift rises vs baseline | Lower floor, tighten `g_max`, or apply floor only to outputs that matter |
| Predictor "cheats" by overreacting to a noise slot | Floor satisfied, probes unchanged | Always stack on SIGReg; judge by probes, not by the SUR loss |
| JVP estimate inaccurate for large σ_i | Big gap in the 5.1 sanity check | Smaller nudge (e.g., 0.5σ) or finite differences for those slots |
| Floor & ceiling fight over the same slots | λ_f & λ_c both climb, never settle | Report it; try floor on outputs F & ceiling on memory separately |
| Base already keeps everything (Phase 1 NO-GO) | Probes pass | Harder setting: distractors, pixels, longer horizon |
| Nothing beats SIGReg | Same metrics | Negative result: write it up (still useful) |
| Too slow | > 2–3× cost | Fewer slots per batch, compute SUR every N steps |

---

## 9. Things NOT to do

- Don't train or fine-tune large pretrained JEPA models (V-JEPA etc.). Read their code only if useful.
- Don't let thresholds `m` or `g_max` receive gradients.
- Don't claim novelty in any write-up until the Phase 0 related-work check is done.
- Don't run big sweeps before Phase 1 says GO.

---

## 10. References (verify links in Phase 0; some may have moved)

- LeJEPA / SIGReg (Balestriero & LeCun): https://arxiv.org/abs/2511.08544 · code: https://github.com/rbalestr-lab/lejepa
- LeWorldModel (JEPA world model, end-to-end, one GPU): https://arxiv.org/abs/2603.19312 (find official code)
- R2-Dreamer (decoder-free Dreamer with an internal anti-collapse objective, useful comparison): https://arxiv.org/abs/2603.18202 · code: https://github.com/NM512/r2dreamer
- DALI (perturbing a latent dimension changes imagined rollouts, used as a diagnostic): https://arxiv.org/abs/2508.20294
- Jacobian regularization for world-model rollouts (the "opposite pressure" we must balance): https://arxiv.org/abs/2501.00195
- Per-direction variance vs rollout damage analysis: https://arxiv.org/abs/2608.23526
- VISReg (notes SIGReg's vanishing gradients under collapse): https://arxiv.org/abs/2606.02572
- Category-conditional collapse in Graph-JEPA (hidden collapse, P4): https://arxiv.org/abs/2608.20516
- VICReg: https://arxiv.org/abs/2105.04906
- Dormant neurons & resets in deep RL (ReDo): https://arxiv.org/abs/2302.12902
- SAC automatic temperature tuning (Lagrange-style knob): https://arxiv.org/abs/1812.05905
- GECO, "Taming VAEs" (constraint-based auto-weighting): https://arxiv.org/abs/1810.00597
- DreamerV3 (free bits, the floor analogy): https://arxiv.org/abs/2301.04104

---

## 11. First message to send Caleb

After reading everything, reply with:
1. A 5-bullet summary of this experiment in your own words.
2. Your pick for base codebase & environments, with reasons.
3. Your Phase 0 + Phase 1 plan with the files you'd create.
4. Anything in this brief that looks wrong or infeasible.
5. Questions you need answered before starting.

---

## Decision log
- 2026-12-16: Brief created for standalone repo `jepa-research`. GO/NO-GO gate after headroom check; SIGReg is the baseline to beat; thresholds measured, not learned; persistence allowed, amplification penalized.
