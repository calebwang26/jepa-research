# Eval pause, 2026-12-18 ~17:12 UTC: how to resume

Caleb took the Mac offline. All three eval boxes (eval-dev i-0f3b77dd344782336, eval-b i-0d51cfb9270b25e8a,
eval-c i-02f076bc00597241c) were terminated at 17:12 UTC. No volumes were left. Every finished result is in git on
p6/eval. Jobs that were mid-run were abandoned; rerun them.

## Abandoned mid-run (rerun)
- 200-row protocol score: cube-sigreg-idmenc-s0 (was on eval-b).
- 600-row rescores (episode seeding, `--plan-extra 400`): idm-s2, idm-s2-nap (eval-c), idm-s1-sleep (eval-b).
- I21 proposal chain: idm-s2 (was running), then none-s1, none-s2, idm-prog-s0, idm-slow-prog-s0, idm-slow-s0,
  bc-s0, idmshuf-s0. Done: idm-s0, idm-s1, none-s0, none-s0-randinit0 (results/phase3/eval/diag/i21_*).
- Ring health on the final checkpoint of none-ring-s0 (training paused before epoch 5). Epoch-4 smoke only.

## Unscored at pause (from the master)
- Finished training, need a 200-row score: idmenc-s0, idm-ddrift-s0, none-ddrift-s0.
- Paused mid-training, will resume: none-ring-s0, idm-fovea-s0, idm-prog-s1, idm-prog-s2, none-prog-s0.

## 600-row pass status
Done at 600: none-s0, none-s1, none-s2, idm-s0, idm-s1, idm-slow-s0, idm-s0-nap.
Still to do, most important first: idm-s2, idm-s2-nap, idm-prog-s0, idm-slow-s1, idm-slow-s2, idm-s0-sleep,
idm-s1-nap, idm-s1-sleep, none-s1-nap, none-s2-nap, none-s0-nap, idm-slow-s0-nap, idm-s2-sleep, idmshuf-s0,
bc-s0, idmenc-s0. Later: idm-prog-s1, idm-prog-s2.

## Cost-weight lines still owed (master's decisions)
- idm-prog-s1, idm-prog-s2: `--only-variants mask`, paired against each run's own protocol 200 rows.
- none-prog-s0: `--only-variants mask,only`. No 600 rescore unless turn-needed moves by more than 10 points.
- Done: idm-prog-s0 and the idm-s0 control (diag/costw_README.md).

## Relaunch (the local helper scripts live in ~/jepa-eval-logs, outside git)
1. Launch a box: `MAX_HOURS=6 bash ~/jepa-eval-logs/launch-c.sh` (g6e.xlarge spot, tag Project=jepa-research,
   SSH only from Caleb's IP, 6 h auto-terminate). Wait for /scratch/READY and DATA_OK.
2. Scoring queue (the runs.txt order is the priority):
   `cd ~/GitHub/jepa-research-train && nohup caffeinate -is scripts/aws/eval_queue.sh <box-name> results/phase3/eval/runs.txt ~/GitHub/jepa-research-sur/outputs > ~/jepa-eval-logs/queue.log 2>&1 &`
3. 600-row streams (the script survives dropped ssh links; two streams per box need different tags):
   `nohup caffeinate -is ~/jepa-eval-logs/rescore-ka.sh <ip> a 400 <run> <run> ... > ~/jepa-eval-logs/rs-a.log 2>&1 &`
4. I21 chain: `~/jepa-eval-logs/chain-i21.sh` (first rebuild the frame cache with /scratch/build_cache.py, ~21 min;
   it skips nothing, so drop the finished arms from its list first).
5. Cost-weight lines and the idm-prog-s2 600 rescore: edit IP in `~/jepa-eval-logs/evening.sh`, run it.
   It waits for each protocol score and then pairs the results with `costw_pair.py`.
6. Ring: `python scripts/diag/ring_health.py --run /scratch/outputs/cube-sigreg-none-ring-s0 --clips 512 --out ring.json`
   on the final checkpoint. Report the clump moments and theta_zero_frac (PR #57 review items 3–4).

## PR fix branches (review of #59 and #60)
- i14/snapback: WIP commit fce1cae. No fixes made yet; the plan for each item is in that commit's message.
- i16/precision: WIP commit 050e33b. Merged with main; fixes 1, 2, 3 and 5 are in the code but have no tests, and fix 4 is only a metrics note (the idea doc is not updated). The branch is RED: tests/test_precision.py is 15 passed, 2 failed (test_eval_run_refuses_a_leaky_precision_file builds files without the new fit record; test_precision_fit_cli_on_a_recording calls the old check_precision_leak, now check_precision_file(pt, h5, ckpt, plan_episodes, plan_seed)). The rest of the suite was not run. Next: fix those tests, add tests for the fixes, update docs/ideas/I16, run the full suite.

## Queue for eval-d on 2026-12-19 (g5.2xlarge, A10G, auto-stop 16:59 UTC, powers off after 45 idle minutes)

The A10G scores of idm s0-2 and none s0-2 are the baselines (done: diag/xgpu_a10g_*). If the box is reclaimed and there is no A10G: rescore the baselines on the card we get first, and tell the master the added cost if it passes $1.

1. Now: I23 round 1 recording on idm-s0 (1,200 episodes, branch i23/practice-rows; the same command resumes it).
2. idm-s1, idm-s2: `scripts/diag/ddrift_matched_square.py --square-from` the idm-ddrift-s0 config.
3. After round 1: the I22 dev rows (`record` without practice flags) on idm-ddrift-s0; report pooled skill at the horizon and first plans whose dream arrives while reality does not, against idm-s0's 0.63 and 105 of 394.
4. I23: M1, its matched control, round 2 and 3 (docs/worker-briefs/practice-retraining.md). Report the retraining time and projected cost (cap $12) before round 2.
5. ~12:20: idm-ddrift-s1, -s2: eval_run (clean, plus a square in view with a different square in the goal), and the matched pass.
6. ~12:00-14:15: none-ddrift-s1, -s2, idm-dflicker-s0, idm-dfixed-s0: clean, 200 rows, contact-by-turn rows.
7. For all six distractor runs: drift on clean and square frames with both readers (dream_offset.py), and on the same 10,250 frames effective rank, within-episode-constant share and colour share (ddrift_notes.py, ddrift_swap.py).

Report, clean scenes: all / must-move / turn-needed, paired per seed and pooled against idm s0-2, plus the four contact-by-turn rows. Prediction on record: the gain is in "contact at start, turn needed".
Report, square in view: net episodes lost per pair, the pooled difference of differences with its sign test, and "contact at start, no turn" separately. A yes needs a pooled IDM loss of 20+ net and a ddrift loss within +-10.
