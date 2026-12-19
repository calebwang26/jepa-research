# Where the evaluation stands, 2026-12-19 19:40 UTC

**No evaluation box is running.** All were closed tonight, their volumes deleted. Results are in git; checkpoints of the practised models are in ~/jepa-eval-logs/i23/runs/, recordings in ~/jepa-eval-logs/i22_a10g/ and i23/. In-between training snapshots were not kept.

**Done tonight** (rules in `scripts/diag/pass_mark.py` and `own_plan_dreams.py`, all fixed before the scores; numbers in results/phase3/README.md):
- Repaired practice on idm s0-2: confirmed on the 200 test rows, held on the 394 dev rows.
- The same on idm-ddrift s0-2: confirmed, held.
- The square's dreams on the models' own plans: position better (SUPPORTED), yaw worse.
- none-s0 practice: one descriptive seed, no clear planning gain.

**Next:** when idm-s3, -s4, idm-ddrift-s3, -s4 are trained, score them on an A10G: 200 rows, pose15, drift in both forms and with both readers, swap shares, rank, and the 394 dev rows (`reality_fitness.py record`, folder names as in `pass_mark.py` load_dev). Then `pass_mark.py idm idm-ddrift --five`.

**Decided:** old-form practice loop stops at round 2. Own plans against random: open, not re-opened before the five-seed verdict. No seeds 1 and 2 for idm-dfixed. none-ddrift closed. Practice needs no seeds 3 and 4 (both verdicts are final at three seeds).

Closing a box: `~/jepa-eval-logs/close_box.sh <letter> <instance> <volume> [check]` copies off, verifies checksums, terminates, deletes the volume, and stops at the first doubt.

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
