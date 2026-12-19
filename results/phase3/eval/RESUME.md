# Where the evaluation stands, 2026-12-19 16:10 UTC

**Boxes (all A10G g5.2xlarge, power off by themselves at about 21:00 UTC; addresses in ~/jepa-eval-logs/eval-<x>.ip):**

| box | running |
|---|---|
| eval-d | I23 control 2's score; then near scenes and drift for the I23b models |
| eval-e | dev recordings for `own_plan_dreams.py` (five models, one after the other) |
| eval-f | repaired practice (0.5) on idm-s1; R on idm-s1 finishing; none-s0 practice |
| eval-g | repaired practice (0.5) on idm-s2; recording for practice on idm-ddrift-s0 |
| eval-h, eval-i | practice on idm-ddrift-s1 and -s2 (recording, then model and control at 0.5) |

Everything logs to ~/jepa-eval-logs/i23.log. All box jobs skip finished steps when started again.

**Decided:** old-form practice loop stops at round 2 ("not evaluated at round 3"). Own plans against random: open, nothing more spent on it. No seeds 1 and 2 for idm-dfixed. none-ddrift closed.

**Verdicts still to take, all by `scripts/diag/pass_mark.py` (rules fixed before the scores):**
- `--practice repaired51`: repaired practice on idm s0-2.
- `--practice repaired51 --family idm-ddrift`: practice on the square-trained models.
- `own_plan_dreams.py`: does the square make the imagination of the model's own first plans more accurate?
- After idm-s3, -s4, idm-ddrift-s3, -s4 are trained (tonight): score them on an A10G, then `idm idm-ddrift --five`. A practice arm goes to seeds 3 and 4 only if its three-seed verdict is open. About 2.5 box-hours for the four base models, 2 to 2.5 per practice seed.

When a box is done: copy what is wanted from /scratch, terminate it, delete its 120 GB volume (it is not deleted automatically), and check that none is left "available".

---

# Older: the pause of 2026-12-18 ~17:12 UTC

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
