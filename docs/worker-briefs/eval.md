# Worker brief: one-command evaluation of a training run

Report to the master agent (session `jepa-research-64`) by SendMessage. Branch `p6/eval`, own worktree, PR to main; the master reviews and merges. Read `CLAUDE.md`, `docs/brief.md` and the README decision log first.

## Why
Twelve training runs (4 arms x 3 seeds, 5 epochs each on Cube) finish from about 2026-12-17 16:00 UTC. The existing scripts (`scripts/cube_plan_check.py`, `scripts/cube_rotation_check.py`, `scripts/headroom_pretrained.py`) only score *published* models. We need the same measurements on *our* checkpoints, identical for every arm, so the comparison is fair and nobody hand-picks numbers.

## Build
1. `scripts/eval_run.py --run outputs/<run> [--ckpt <file>]` writes `results/phase3/eval/<run>/metrics.json` (+ per-episode CSVs). Three parts, each can be skipped with a flag:
   - **Note health and probes.** Effective rank, dead slots. Probes on held-out episodes (the validation split the trainer uses; the same episodes for every run): cube position, gripper open, gripper yaw (x2 symmetry), cube yaw (x4), relative yaw (x4). Linear AND a nonlinear readout (kNN or boosted trees), as in `cube_rotation_check.py`. Report R^2.
   - **Dream drift.** From held-out clips, roll the predictor forward open-loop with the real actions for k = 1..10 steps; error against the encoder's notes of the real future frames, divided by the spread of those notes. Report k = 1, 5, 10. Also report the copy-last-note baseline so the numbers have a reference.
   - **Planning.** The `cube_plan_check.py` protocol (200 episodes, seed 42, CEM, success = cube within 4 cm), loading the policy from our checkpoint instead of Hugging Face. Report overall success plus the two subsets: must-move (the cube has to move; pick the threshold from the Phase 1 results and state it) and turn-needed (the cube must rotate).
2. `scripts/eval_summary.py results/phase3/eval/` writes one Markdown table: per arm, mean +/- 95% CI over seeds (t-distribution), for every metric; marks an arm as "not a win" if probes improve but drift gets worse (CLAUDE.md rule).
3. Tests on tiny fake data for the drift maths, the subset masks, the CI formula, and checkpoint loading (round-trip with a checkpoint written by `Trainer`).

## Check it against known numbers
Run the pipeline on the published `quentinll/lewm-cube` and reproduce the Phase 1 numbers in `results/phase1/README.md`. If they don't match, find out why before trusting it on ours.

## Practical
- A real partial checkpoint to develop against: `/Users/calebwang/GitHub/jepa-research-sur/outputs/cube-sigreg-none-s0/` (pulled from the box every 10 min; `resume.pt` and epoch checkpoints). Read only.
- GPU: probes and drift are cheap; planning needs a GPU and simulators. Tell the master before launching anything. Eval budget is about $10 in total for all 12 runs, so measure the per-run cost on one run first and report it. Data on a box comes from snapshot `snap-0561d09909842cfe2` (see `scripts/aws/train.sh`).
- Do not edit `third_party/le-wm`. Do not touch running training boxes.
- Report: what was built, the published-model reproduction, per-run eval time and cost, anything the brief got wrong.
