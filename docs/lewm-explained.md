# How LeWorldModel works (one page)

Written from the code, pinned at commit [`8edfeb3`](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac). Links point to the exact lines.

**The picture to keep in mind:** the model watches the world as a slideshow. For each slide it writes a short note (192 numbers). It learns to guess the *next* note from the last few notes plus the action taken. To plan, it imagines notes for different action sequences and picks the one whose final note looks most like the note of a goal picture.

```
image ──► encoder (ViT) ──► projector ──► z  (192 numbers = "the note")  ◄── probes & SUR attach here
                                          │
last 3 notes + last 3 actions ──► predictor (transformer) ──► pred_proj ──► guess of next z
```

## 1. Encoder: image → note
- A small Vision Transformer (ViT-tiny, about 5M parameters), trained from scratch (`pretrained: false`). It reads a 224×224 image and outputs one summary vector, the [CLS] token. ([model config](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/model/lewm.yaml), [`encode`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L29-L45))
- A **projector** (2-layer MLP with BatchNorm) turns that vector into `z`, the note. *Why the projector?* The paper says the ViT's last normalization layer fights the anti-collapse rule; the projector gives SIGReg a space it can actually shape.
- Each image is encoded **on its own**. The note for slide 60 knows only what slide 60 shows.

## 2. Predictor: last 3 notes + actions → next note
- A 6-layer transformer ([`ARPredictor`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L244-L285)). It's *causal*: each position can look only at earlier positions, never ahead.
- **Actions** steer it through "AdaLN": each layer's normalization is shifted and scaled by the action. This starts at zero, so at first the actions have no effect and the model learns to use them gradually. ([`ConditionalBlock`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L88-L112))
- **Memory = exactly 3 notes.** `history_size: 3`, and the predictor's position table is built for exactly that many frames (`num_frames: ${history_size}`). With `frameskip: 5`, one note covers 5 env steps, so the model's memory reaches back ~15 env steps. Anything older is gone, both in training and in imagination ([`rollout`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L61-L113) keeps only `emb[:, -3:]`).
- There's **no hidden "running state"**: the notes themselves are the only memory.

## 3. Training loss: guess well, but don't collapse
([`lejepa_forward`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/train.py#L17-L45))
- Each training example is **4 consecutive notes** (3 of context + 1 to predict). The model guesses notes 2–4 from notes 1–3.
- `pred_loss`: mean squared error between guessed and real notes.
- `sigreg_loss`: SIGReg on all notes in the batch. **Intuition:** look at the batch's notes from 1,024 random angles; from each angle, the spread of values should look like a bell curve (a standard Gaussian). If every note were identical (collapse), every angle would show one spike, not a bell curve, and the penalty would be huge. ([`SIGReg`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py#L10-L36))
- `loss = pred_loss + 0.09 × sigreg_loss`. There's no EMA target and no stop-gradient: gradients flow into the target notes too. SIGReg alone is what stops the cheat.
- **For us:** SIGReg pushes every slot toward spread ≈ 1. So "every slot has variance" is roughly guaranteed; "every slot carries *useful* information" is not. That gap is what SUR targets.

## 4. Planning: imagine, score, act, repeat
([`get_cost`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L128-L153), [CEM config](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/eval/solver/cem.yaml))
1. Encode the current image and the **goal image** into notes.
2. **CEM** (cross-entropy method), a guess-and-refine search: sample 300 random action plans, imagine each 5 notes ahead (= 25 env steps), score each by `‖final imagined note − goal note‖²`, keep the best 30, sample new plans near those, repeat 30 times.
3. Execute the plan's actions, then replan from the new image (MPC).
- The evaluation picks a goal 25 steps ahead in a recorded episode and gives the planner 50 steps.
- **No value function or reward.** The only "score" is distance to the goal note. This matters for SUR extension 5.6.2.

## 5. Where the planner's latent lives
`z = projector(ViT CLS token)`, i.e. `info["emb"]` in [`encode`](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py#L40). Imagined notes are `pred_proj(predictor(...))`, which lands in the same space. **Probes, effective rank, and SUR all attach to `z`.** For hidden collapse (P4) we also check the raw CLS token *before* the projector.

## What this means for our experiment
- **Probe targets exist.** The datasets carry `proprio` (Two-Room) and `proprio` + `state` (PushT) columns ([data configs](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/config/train/data)). Exactly what each column contains still needs checking in Phase 1.
- **The env can be set to a given state.** Evaluation calls `_set_state`, which we need to measure real-world chaos for `g_max` (brief 5.5). We still need to check it's clean: same state in → same trajectory out.
- **Cue task needs a longer window.** Raising `history_size` from 3 to ~20 notes (~100 env steps) means training on ~21-note sequences instead of 4. That's a big jump in compute per example. Plan for it on AWS.
- **Config mismatch to check:** the repo's training config says `max_epochs: 100`; a secondary summary of the paper said 10. We'll trust the code, but confirm before comparing training cost.
