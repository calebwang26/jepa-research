# Brief: I23b, expert clips in the planner's form

For the Evo chat (training-side code). Reviewer and merger: the master agent chat. Scoring: the eval chat.
Branch `i23b/expert-planner-form` off `main`. One PR, sent to the master agent; do not merge it yourself.

## Why

In `sleep.mode=practice` the two halves of a training batch enter in different forms (`sleep.py`, `SleepTrainer.losses`):

- expert clips go through `dream(model, z, a, H, k)`: three real notes of context, and only the last position of each window is scored;
- practice plans go through `Practice.imagine`, which is `planner_rollout(context=1, window=3)`: one real note, then imagined ones.

So during this training a context of one or two notes occurs only in the model's own plans. The planner always starts from one note. The predictor can therefore learn "short context: this is one of my own plans, and those usually miss the cube", and nothing in the batch shows it expert behaviour in that form.

Evidence (eval chat, 400 held-out frames, hand 5 to 10 cm from the cube, the expert's own actions, dreamed from one note): true grasps imagined in the hand in 95% of cases for the starting model, 39% after one round of practice, 8% after two; 97% for the control that saw expert clips only. Planning has not paid for it yet, but the model is losing the grasp it should keep.

## What to build

One config key, `sleep.practice.expert_planner_share` (float, 0 to 1, default 0.0).

- **0.0 must be today's behaviour exactly**: same loss value, same logs, same files. Existing practice runs and their controls must resume and be recognised as the same run.
- With share s > 0, in every batch the first `round(s * n_expert)` expert clips are dreamed the planner's way and the rest as today:
  `planner_rollout(self.model, z[:, H-1:], a[:, H-1:], context=PLANNER_CONTEXT, k=k, window=PLANNER_WINDOW)` scored against the same targets `z[:, H:H+k]`. (Check the action alignment against `dream`: frame H is predicted with action a[H-1] in both.)
- Every example still counts the same in the loss, whatever its form (clip in the old form, clip in the planner's form, practice plan).
- It must also work with `sleep.practice.share=0` (the control): the early return for "no practice plans" must not skip it.
- Logs: per-step `expert_planner_mse_k*` when s > 0. At every check (`practice_events.csv`) add the expert-clip dream error from one note on the held-out expert clips, beside the existing three-note error, **for every practice run whatever s is**. It is a measurement only: the step that is kept is still chosen by the lowest held-out practice error.
- `refuse_another_run`: a folder made with another `expert_planner_share` is another run and is refused (add the key to `SAME_RUN`; a folder written before this key existed counts as 0.0).
- Refuse the key outside `sleep.mode=practice`, and values outside 0 to 1.

Do not change `planner_rollout`, the selection rule, the held-out split, the run naming or anything on the eval side.

## Tests

- s = 0.0 gives the same loss as `main` on a fixed batch (bit for bit) with and without practice plans.
- s = 1.0: the expert loss equals `planner_rollout` computed by hand on the same clips; s = 0.5: the split sizes and the example-weighted mean.
- Gradients reach the predictor only; encoder and projector stay frozen.
- The control path (practice share 0, s = 0.5) trains and writes the new column.
- A folder with another `expert_planner_share` is refused; an old folder without the key is accepted as 0.0.
- The key is refused in `sleep` and `nap` modes and out of range.

Run the targeted tests (`tests/test_practice.py`, `tests/test_sleep*.py`, whatever you touch). **Do not run the full suite**: only one may run on the Mac at a time and the master agent runs it before merging. Say in the PR which tests you ran.

## How it will be used (eval chat, after the merge)

From `idm-s0` on the round-1 record that already exists, no new recording:

- **M1b:** `sleep.practice.share=0.5 sleep.practice.expert_planner_share=0.5`, 4,000 steps, its own round number.
- **Control 1b:** `sleep.practice.share=0 sleep.practice.expert_planner_share=0.5`, stopped at M1b's chosen step.

## Pass mark (written before the code exists; decision log, 2026-12-19)

- **Side effect removed:** M1b imagines at least 80% of the true near grasps in the hand on the one-note probe (starting model 95%, M1 39%, random-plan control 78%).
- **Gain kept:** M1b beats control 1b on the 200 test rows (paired sign test p < 0.05) and wins more than it loses on no-contact starts.
- **False belief gone:** the far gripper probe is under 20% (starting model 77%).
- All three: the loop is rerun in this form and the replication seeds get it too. Side effect still there: the shortcut is not the cause and the arm stops.

## Report

One message to the master agent with the PR number, what you ran, and anything in the code that surprised you (for example another place where the two halves differ: normalisation, autocast, dropout, the number of scored steps).
