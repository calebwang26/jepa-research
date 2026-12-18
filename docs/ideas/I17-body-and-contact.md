# I17 · Body block + contact gate: know your own body, and objects stay put unless touched

**Source:** 🧠 the parietal body schema (where my hand is, what it touches, kept apart from the world) and object permanence (things don't move by themselves) · **Targets:** partial collapse (cube rotation), dream drift, and contact, which our eval shows is the bottleneck · **Lit verdict:** Partly done: both halves have close prior work (below). A reserved, action-conditioned body block in a SIGReg LeWM, and a contact gate on the non-body part of a CEM planner's predictor, were not found in a few searches · **Status:** built (2026-12-18), switches `streams.body` (`-body`) and `predictor.contact_gate` (`-cgate`); first launch `cube-sigreg-idm-body-cgate-s0`

## Why this idea

What we know so far:
- **Plain SIGReg doesn't keep the cube's rotation.** IDM (guess the action from two frames) brings rotation in, but its imagined rollouts drift more.
- **Contact is where planning fails.** In our IDM eval, 110 of the 129 failures on must-move episodes are "the cube barely moved". Success is 83% when the gripper is already touching the cube at the start, and 32% when it isn't. The model is bad at getting the hand onto the cube and at predicting what happens when it gets there.

Two things the brain does that a plain JEPA doesn't:
1. **It keeps a separate model of its own body.** The parietal cortex tracks where the hand is and what it touches, using signals from the body itself (joint sense, touch). That map is kept apart from the map of the world.
2. **It assumes objects stay put unless something touches them.** Infants are surprised when a ball moves on its own. Most of the world, most of the time, is still. What changes it is contact.

A plain LeWM has neither. Its note is one undivided list of 192 numbers, and its predictor is free to move every number at every step. Nothing says "these numbers are the arm" or "the cube can't move unless the hand is on it".

## The design: two parts, two independent switches

Both are off by default. When off, training is bit-identical to before (tested), and the saved model is LeWM's plain JEPA.

### (A) Body block: `streams.body.enabled=true` (run name `-body`)

**Intuition first.** Set aside 24 of the 192 numbers in the note (dims 120 to 143, next to I13's `prog` and `slow` blocks) and give them one job: be the robot's sense of its own body. We teach that job with something the robot really has, its proprioception: where the gripper is (x, y, z), which way it is turned, how open it is, and whether it is touching something. A real robot reads these from its joint encoders and gripper sensor. This is not cube state, and the cube is never a target.

**The test the block has to pass:** "if I send this command, where will my hand be next?" That question can only be answered if the block knows where the hand is now and the head knows how commands move it. So two small heads read **only the block**:

| Head | Input | Predicts | Weight |
|---|---|---|---|
| Forward model (MLP, 128 hidden) | block at time t + the action chunk between t and t+1 | proprio at t+1 | 1 |
| Readout (linear) | block at time t | proprio at t | 0.25 (`readout_frac`) |

Then `loss = 0.1 × (forward error + 0.25 × readout error)`.

**Why only the block.** The heads see nothing but the block, so this loss can only push gradient into those 24 dims. The rest of the note is left to the prediction loss and SIGReg. This matters because of the main risk (below): supervising the hand from the whole note can push the cube out.

Choices, and why:
- **Targets** (7 numbers): effector x, y, z; cos and sin of **twice** the gripper yaw; gripper opening; contact. Each is z-scored over the whole recording, so all count about equally and the loss reads about 1 for a head that knows nothing. Why twice the yaw: the two-finger gripper looks the same every 180°, so the plain angle can't be read from pixels (the eval's gripper probes use the same 2×).
- **Raw action as the head's input**, not the action encoder's output, so this term never trains the action encoder.
- **Weight 0.1.** IDM uses 1.0, the value from Strohm et al. 2610.03137. Our block loss is narrower: one 24-dim block with a standardised target that starts near 1, like the `slow` block's loss, whose 0.1 was picked by matching the prediction loss's pull on the encoder (`scripts/stream_grad_norms.py`). The weight is not measured for the body block yet; measure before any sweep with `scripts/stream_grad_norms.py <run> streams.body.enabled=true streams.body.weight=1.0`.
- **Range** `[-72, -48]` = dims 120..143 of 192. The same non-overlap check as `slow` and `prog`; the saved `config.yaml` names the exact dims.

### (B) Contact gate: `predictor.contact_gate.enabled=true` (run name `-cgate`)

**Intuition first.** Split the note into the body block and everything else (the "world" part). Normally the predictor guesses the whole next note. With the gate, it still guesses the body freely, but for the world part it has to say how likely the hand is touching something during this step. If not, the world part is predicted to **stay where it is**:

```
body dims:   next = pred
world dims:  next = z_t + g × (pred − z_t)       g = P(contact during this step)
```

With g = 1 this is exactly the plain predictor (tested); with g = 0 the world part is copied forward unchanged.

`g` comes from a small head (64 hidden) that reads the current note and the action: `g = sigmoid(head([z_t, act_emb_t]))`. It is trained with binary cross-entropy against the recorded gripper contact during the step (the larger of the contact values at the step's two ends; contact is a force reading in [0, 1]).

**What `-cgate` really is: a note supervised by the contact sensor, plus a gate.** The contact head reads the note z_t and the action embedding, so its loss flows back through them by default. The encoder, the projector and the action encoder all learn to carry "is the gripper touching something" in the note, not only the gate head. In plain terms, the model uses the robot's contact sensor as a training label for its whole picture of the scene, not just for the gate. Read every `-cgate` result that way: it mixes two effects, (1) a contact-supervised note and (2) the stay-put prior in the predictor. To separate them, `predictor.contact_gate.detach_inputs=true` (default false, so the first run `cube-sigreg-idm-body-cgate-s0` stays reproducible) stops the loss at the head's inputs, and then only the gate head learns from contact.

**What this asks of the encoder.** If the world part must stand still whenever nothing is touched, then everything that moves without contact (the arm itself) has to live in the body block. The gate pushes the arm into the body block and the cube out of it, so the split means something.

Choices, and why:
- **The prediction loss does not train the gate** (`detach_gate: true`). Only the contact BCE does. Otherwise the prediction loss could hold the gate open everywhere to avoid moving the arm into the body block, and the prior would be lost. `detach_gate=false` turns this into a softer version where both train it.
- **The gate starts open.** The head's last layer starts at zero weights with bias 4 (g = 0.98), so training starts as almost the plain predictor and the gate closes only where the head learns there's no contact. Prior work found gates that start or drift shut can stay shut and break planning (Modeling What Changes 2609.02046: 0% planning).
- **Logged every row:** `cgate/gate_mean`, `cgate/gate_shut` (share with g < 0.5), `cgate/contact_rate`, `cgate/gate_contact_corr` (correlation of g with the recorded contact), `cgate/bce`. If `gate_mean` falls far below `contact_rate`, or the correlation stays near 0, the gate is broken.
- **Same gate everywhere.** The gate lives inside the model (`GatedJEPA`, a subclass of LeWM's JEPA, `src/jepa_research/contact_gate.py`) as an override of `predict`. Training, the rollout loss (`rollout.k > 1`), sleep's dreams, SUR's JVP, the eval's drift and the CEM planner all call `predict`, so all use the same gate (tested for the dream and for the planner's `rollout`). `config.json` names `jepa_research.contact_gate.GatedJEPA` as its `_target_`, so stable-worldmodel's `load_pretrained` (what `cube_planning.py` uses) rebuilds it with no planner change (tested). The eval box needs `jepa_research` importable, which `scripts/eval_run.py` already arranges.
- **Body range.** The gate uses `streams.body.range`. Without the body block, give `predictor.contact_gate.body_range=[lo,hi]` (run name then has `-cgate` only). Refused with a clear error: no body range at all; a `body_range` that differs from an enabled `streams.body`; a range overlapping an enabled `slow`/`prog`; the gate together with `evo` (evo edits rows of the predictor's output layer, which the gate then mixes with z_t).
- **Contact is close to a privileged signal, and the arm learns from it.** On Cube it comes from the simulator (gripper pad force / 50). A real robot with a force or tactile sensor on the gripper has the same signal, so we treat it as a body sense, but it is less ordinary than joint angles. With the default `detach_inputs=false` the whole note is trained on it (above). Say so when reporting.

## How this differs from I03 and I04

- **[I03](I03-sensor-grounding.md) (predict real sensors)** was marked Done and skipped. The I03 heads read the **whole** latent and ask about **now**. I17 differs in three ways: (1) the heads read a **reserved block only**, so body supervision can't crowd the cube out of the rest of the note; (2) the main head is a **forward model** (block + action → next proprio), so the block has to hold what lets you predict the body's next state, not just a snapshot; (3) part B uses the body/world split **inside the predictor**, not only as an extra loss.
- **[I04](I04-efference-copy.md) (predict only the unexplained part)** predicts a residual for the **whole** latent, and AD-WM notes that absolute and residual prediction have the same optimum. The contact gate is a residual too (z_t + g × change), but the gate is **not learned from the prediction loss**: it comes from a real sensor (contact). That makes "no change" the default for the world part whenever the hand isn't touching. This changes which solutions are cheap, not just how optimisation goes.

## Main risk, and the main test

Hara & Suzuki (2610.01224) supervised only the hand on Cube and the cube's readout error got **worse** (0.96 → 3.49 cm). Body-only targets can push object information out of the note. That is why the body loss is on the block only, at a small weight.

**The main test:** the eval's per-block readers (`probe_block/...`, picked up automatically from `streams.body.range` in the saved config) must show:
1. cube position and yaw stay readable from `body_rest` (the 168 non-body dims) at least as well as from the whole note of `sigreg` / `sigreg+idm`;
2. the `body` block reads the gripper (gripper probes high) and holds **little** cube information.

If (1) fails, the body block cost us the cube and A has lost, whatever planning does.

## What has to be true for it to count

Against `sigreg` and `sigreg + idm`, mean ± 95% CI over ≥ 3 seeds:
- **Planning:** must-move and turn-needed success (and the pose-aware success, since the headline checks position only). The specific hope for B: the no-contact-at-start episodes (32% for IDM) improve.
- **Dream drift no worse.** If probes improve but drift gets worse, it hasn't won (CLAUDE.md). B's prior should, if anything, reduce drift on the world part.
- **The main test above** (cube info stays out of the body block and in the rest).

## Runs (Cube) and launch overrides

All on top of `configs/cube.yaml`:

| Run | Overrides |
|---|---|
| `cube-sigreg-idm-body-cgate-s0` (first launch) | `aux_loss=idm streams.body.enabled=true predictor.contact_gate.enabled=true seed=0` |
| `cube-sigreg-idm-body-s0` | `aux_loss=idm streams.body.enabled=true seed=0` |
| `cube-sigreg-none-body-s0` | `streams.body.enabled=true seed=0` |
| `cube-sigreg-none-body-cgate-s0` | `streams.body.enabled=true predictor.contact_gate.enabled=true seed=0` |

The eval needs nothing new: it reads the body block's range from `config.yaml` and rebuilds the gated model from `checkpoints/config.json`.

**Step time** (tiny CPU smoke model, batch 16, median of 20 steps after 5 warm-up steps, best of 2 repeats; not a GPU number): plain 142 ms, body 161 ms, body+cgate 158 ms, idm 214 ms, idm+body+cgate 211 ms. The differences are within run-to-run noise (about 10%). The heads are tiny next to the ViT and the 6-layer predictor, so the GPU overhead should be smaller still. Data: the four proprio columns are read once at start (about 2M rows × 6 numbers on Cube), then each clip is an index lookup.

## Known limits (not fixed)

- **Contact between frames.** Frames are 5 env steps apart; a touch that starts and ends between two kept frames is missed by the contact target.
- **The gate tracks force, not touch.** OGBench's contact value is the right pad's contact force / 50, clipped to [0, 1]: continuous, one pad only. A light touch reads near 0 and a firm grip reads 1, so the gate opens with how hard the gripper presses (on the right pad), not with whether it touches at all. A soft push of the cube with the left finger or the gripper's side can leave g low while the cube moves.
- **The gate head never sees imagined notes in training.** It is trained only on real notes (the predictor's context). In the planner, after the first step, it reads the predictor's own guesses, which can sit off the real notes' distribution, so its contact judgement there is untested. A `rollout.k > 1` run passes the gate through its dream but its BCE is still on real notes only.
- **NaN proprio rows** (a broken recording row) stay NaN in the targets and are skipped by the body loss (`masked_mse`, logged as `body/nan_frac`); NaN contact counts as 0 (no contact).
- **Things that move without contact.** The cube settling or falling after release moves the world with g low. The gate is soft and the target covers both ends of the step, so this mostly falls inside the window, but not always.
- **24 dims must hold the whole arm** (pose, yaw, gripper and whatever else of the arm the camera sees) if B's prior is to be met. Watch `body/eff_rank` and the `body` block's gripper probes.
- **Not tested on real Cube data locally** (102 GB file). The data path is tested on a synthetic h5 with the same column names, for both readers.

## Follow-ups

- A predictor-side body term (decode the *predicted* note's body block to the next proprio), like IDM's predictor term.
- Measure the body weight with `scripts/stream_grad_norms.py` on a trained Cube run.
- If the gate works, a per-block version: a second gate for "the cube is being pushed vs lifted".

## Prior work (from the coordinator's check, 2026-12-18; IDs verified there)

Verdict: (A) and (B) are both **partly done**.

**(A) Body block, closest:**
- **PSG-JEPA** (2608.06799), on LeWM and Cube. Training-only heads regress proprio from the **whole** latent (end-effector yaw r 0.11 → 0.98; 30-step open-loop MSE 0.149 → 0.049). No reserved block, no action-conditioned future proprio; plans with an inverse-dynamics planner, not CEM.
- **Criterion-aligned auxiliary losses** (Hara & Suzuki, 2610.01224). Linear heads on encoder and predictor outputs regress the success-criterion quantities on LeWM with CEM; +3.4 points on Cube. Also the negative result above: hand-only supervision worsened the cube readout.
- **Terver et al.** (2512.24497). Proprio as an input encoder plus a CEM cost term.
- Separating what the agent controls from the rest: **Iso-Dream** (2205.13817), **Denoised MDP** (2206.15477), **TIA** (2106.15612), **ACRO** (2211.00164), **AC-State** (2207.08229).

**(B) Contact gate, closest:**
- **GateL0RD** (2110.15949). A learned gate keeps latents unchanged unless it opens.
- **Modeling What Changes** (2609.02046). A per-object change gate with CEM; its gates stayed shut near rest states and planning came out at 0%. (Why ours starts open and is logged.)
- **FeelWorld** (2607.24267). Contact-gated attention.
- **VT-WM** (2602.06001).
- **SPARTAN** (2411.06890).

What we did not find in a few searches: the gate driven by a recorded contact sensor and applied to the non-body part of a SIGReg LeWM's predictor, inside the CEM planner's rollout. This is a "not found yet", not a novelty claim.
