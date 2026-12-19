# I14 · Snap-back: pull every imagined note back toward real ones

**Source:** 🧠 attractor clean-up (hippocampal CA3 pattern completion, head-direction ring attractors), 🧠 cerebellum-like error correction · **Targets:** dream drift, so that IDM's planning gain can pass the drift rule · **Lit verdict:** Partly done (pieces exist; the exact combination was not found in a few searches, see below) · **Status:** built (2026-12-18), awaiting a GPU eval

Code: `src/jepa_research/snapback.py`, `scripts/snapback_fit.py`, `--snapback` in `scripts/eval_run.py`. Tests: `tests/test_snapback.py`.

## Why this idea

When the planner imagines the future, it feeds the predictor its own guesses. Each guess is a little off, and the next one starts from that slightly wrong note, so the errors pile up. That is **dream drift**. In our scores (2026-12-18, three seeds), the imagined cube position drifts 1.47 cm from the model's own reading at k = 10 for plain `sigreg` and 2.43 cm for `sigreg + idm`. IDM plans much better but drifts more, and CLAUDE.md's rule says a method whose dreams get worse has not won.

The brain has a known answer to this kind of drift. Attractor networks hold an internal state steady by pulling a noisy state back to the nearest pattern they have actually experienced:
- **CA3 pattern completion:** a partial or noisy cue settles onto a stored memory.
- **Head-direction cells:** a ring attractor keeps your sense of heading on a valid "ring" of states even as small errors accumulate.

The world-model version: after each imagined step, nudge the predicted note back toward notes the encoder really produces. Imagined notes that wander into places no real frame ever maps to get pulled back before the next step builds on them.

## What it is (and what it is not)

**Post-hoc and eval-time only.** A finished run is loaded frozen. Its encoder and predictor are never changed, and nothing about training changes. A small clean-up step is inserted between imagined steps:

```
real notes -> predictor -> z1 -> clean-up -> z1' -> predictor -> z2 -> clean-up -> z2' -> ...
```

Because the encoder is untouched, every probe and reader stays exactly the same (the summary checks this). Only the imagination changes.

Three clean-ups, each fitted on training episodes only:

| kind | brain analogy | what it does | training |
|---|---|---|---|
| `knn` | CA3 memory recall | keep a bank of ~50k real notes; replace z by `(1-α)·z + α·mean(k nearest real notes)` | none |
| `dae` | an attractor learned from experience | a small network D learns to undo noise on real notes (`z + noise → z`); apply `z + α·(D(z) − z)` | ~a minute |
| `resid` | cerebellum: learn your typical mistake and subtract it | a small network learns the frozen predictor's *own* errors over a few imagined steps (input: predicted note, the note before it, the action; target: real note − predicted note); apply `z + α·correction` | a few minutes |

Plain-language intuition for each:
- **knn** asks "what do real situations near this imagined one look like?" and moves partway toward their average.
- **dae** learns the *shape* of the set of real notes, so it can push a note toward that shape without storing every example.
- **resid** does not care about the shape of real notes at all. It learns "when the predictor sees this, it tends to overshoot in that direction" and corrects. It is the only one that knows about the predictor's specific bias, and the only one that uses the action.

### Choices made (no one awake to ask, so recorded here)

- **Distance for knn: L2 on the raw notes** (cosine available with `--metric cosine`). SIGReg makes the notes roughly an isotropic Gaussian, so the length of a note carries information that cosine would throw away; and the drift measure and the planner's cost are both L2.
- **Default strengths:** knn α = 0.3 (small on purpose, see pitfalls), dae α = 0.5, resid α = 1.0 (it was trained to predict the exact error, so its natural scale is 1). All can be changed at eval time with `--snap-alpha`.
- **Bank:** 50k notes, every 5th frame (one model step) of random training episodes.
- **resid is trained in two rounds.** Round 1 learns from the plain predictor's rollouts. Round 2 rolls out again *with* the round-1 corrector feeding corrected notes back, so it also learns from the situations it will actually be in at eval time (the idea behind DAgger). Rollouts are 5 steps long, the planner's horizon. Each clip is rolled out twice: **from 1 real note**, because the planner only sees the current frame, and **from 3 real notes** (the model's history), because that is how our drift measure starts. The predictor makes different mistakes in the two cases, and the corrector is used in both.
- **Only the last time position of a prediction is cleaned.** Every imagined step (our drift measure `evaluation.open_loop`, LeWM's planner `JEPA.rollout` called by the CEM solver through `get_cost`) goes through `model.predict` and keeps only its last position. Wrapping `predict` is therefore the one place every imagined step passes. The wrapper lives on the model instance, not as a submodule, so `state_dict` and saved weights are unchanged.
- **`--snap-every m`** cleans only every m-th imagined step (a new rollout is detected automatically), in case cleaning every step is too strong.
- **Untrained = identity:** the networks' last layers start at zero, and α = 0 returns the note unchanged. The tests check α = 0 reproduces the plain eval number for number.

## No leakage

The clean-ups never see an episode the eval scores:
- **Held-out episodes** (probes, both drift measures) come from the run's validation split. The fit uses the training split of the same split logic (same `data_seed`).
- **Planning episodes** are sampled by LeWM's eval from *all* episodes. The fit recomputes those 200 starts, and the 400 extra ones of a 600-start pass (same seed, `cube_planning.planning_episodes`, a pure function shared with the planner and tested equal to the old code) and leaves them out too.
- The fit saves the list of episodes it used in `<kind>.json`. `eval_run.py` refuses to score if any of them is a held-out or planning episode (also in a call that skips planning), and checks the planner's actual episodes again after planning.
- **No record, no score.** If the `.json` is missing, incomplete, or belongs to another `.pt` (it stores the `.pt`'s hash), the eval stops with an error and writes nothing. Always copy the two files together.
- **Same recording.** An episode number only means something within one recording. The fit stores which recording its numbers came from (path, size, date, and a hash of the episode table plus a sample of actions), and the eval refuses another one. A copied or re-chunked file keeps the same hash and is accepted.
- **Same weights.** The fit stores the checkpoint's hash, so a copied run folder is fine and a checkpoint that trained on is refused.
- `--snapback` cannot be combined with `--precision` (I16): that precision was fitted on imagination without snap-back.

## Choosing settings: the dev split

α, k, `--snap-every` and the kind of clean-up can all be changed at scoring time. Trying several and keeping the one that plans best on the 200 episodes we report would be tuning on the test: with enough tries something looks good by luck. So:

1. **Choose on the dev split:** the 400 extra starts of a 600-start planning pass (`eval_run.py --plan-extra 400`; positions 200-599). `eval_run.py` writes their scores as `plan/dev/*`: compare settings on those only. `plan/all/*` of such a pass mixes dev and reported starts, so do not use it for either.
2. **Report on the first 200 starts** (`plan/first200/*`), with the one setting chosen in step 1, for every seed. Do not go back and change it after seeing these numbers. The drift-rule verdict reads `plan/first200/*` when both evals have it.
3. **Write down both** in the Result section: the settings tried, the dev scores, and the setting chosen. The code checks one half of this: a setting that is not the default and has no `plan/dev/*` score gets no planning verdict, in the eval or in the summary. It cannot see which numbers you looked at, so the rest is up to whoever runs it.

The default settings (listed above under "Choices made") were fixed before any score existed, so reporting them on the first 200 needs no dev pass. Dream drift has no dev split: it is measured on the held-out clips for every setting, so do not choose a setting by its reported drift either.

**Depends on PR #68** (`--plan-extra`, merged to main on 2026-12-19). `snapback_fit.py` leaves out the first 200 starts and the 400 extra ones by default (`--plan-extra 400`), so one fit serves both the dev pass and the report. The plain eval it is compared with must be planned the same way (`--plan-extra`, `--plan-seeding`, CEM settings), or the eval refuses.

## How it is measured

Run the eval twice on the same checkpoint: plain, and with `--snapback`. The snap-back eval goes to its own folder, `<run>-snap<kind><α·100>` (e.g. `cube-sigreg-idm-s2-snapknn30`, `-snapdae50`, `-snapresid100`, `-snapknn30e2` for every 2nd step, `-snapknn30k1` for another k than 8, `-snapknn30cos` for cosine). One folder holds one set of settings: a later call with another α, k, metric, step count, fit, drift setting or planning setting is refused instead of merged in. Its metric names are the usual ones (`drift/`, `pdrift/`, `plan/`), so `summary.md` shows plain, knn, dae and resid side by side in the "Runs derived from ..." table, together with:
- **The drift rule against the plain eval** (same checkpoint, same drift clips and settings, same planning episodes and settings: on any mismatch `eval_run.py` stops without writing a score, and the summary prints no verdict): a clean-up that makes dreams drift further has not won, whatever it does to planning. `eval_run.py` also prints this and stores it in `metrics.json` under `snapback.vs_source`.
- **Diagnostics** (`snapdiag/...`):
  - `snapdiag/drift/k*/bank_dist_{real,raw,snap}`: how far notes sit from their nearest real notes, for real future notes, the plain imagination and the snapped imagination. Real notes give the floor.
  - `snapdiag/drift/k*/spread_{real,raw,snap}`: how spread out those notes are across clips. If snap-back collapsed every dream onto a few common states, the distance would drop but so would the spread.
  - `snapdiag/plan/cand_spread_{snap,raw,ratio}` and `elite_overlap`: on every 10th CEM cost call, the same candidate action sequences are rolled out again without snap-back. If the clean-up makes all candidates end in the same place (ratio ≪ 1), the planner can no longer tell them apart. Elite overlap = the share of CEM's top 30 that are the same with and without snap-back.
  - `plan/audit/*` (the planner audit) is computed with snap-back on, including its one-step-error yardstick, so its `_over_onestep` ratios are not directly comparable with the plain eval's.
  - `snapdiag/plan/ms_per_cost_call`, `s_per_episode`: the time cost.

What would count:
1. Dream drift (`pdrift/k10/pos_self_cm`, normalized drift k10) lower than the plain eval of the same checkpoint.
2. Planning success not lower, ideally higher, on the same 200 episodes.
3. No mode collapse: snapped spread close to the real spread, candidate spread ratio not far below 1.
4. Then: on `sigreg + idm` does it bring drift to or below plain `sigreg`'s (~1.5 cm at k10) while keeping IDM's planning?

## Pitfalls (designed around, not solved)

- **kNN pulls toward common states.** "Knowing When to Stop Thinking" (2610.28011) found a kNN penalty toward training latents lowered prediction error but *reduced* success. Hence the small default α, `--snap-every`, and the candidate-spread and elite-overlap diagnostics.
- **Errors along the set of real notes are not fixable this way.** If the imagination drifts from one perfectly plausible state to another plausible but wrong state (the cube imagined in the wrong place, but a real-looking wrong place), knn and dae have nothing to pull against. Only resid, which knows what the predictor tends to get wrong, can address that, and only for systematic errors.
- **Speed.** knn compares every candidate note with the whole bank at every step: a batched matrix product on the GPU, bank kept to 50k, timing logged.
- **Mode collapse.** Reported directly (spreads, mean distance before and after).
- **Expert data.** The bank only holds states an expert visited. Plans that need unusual states may get pulled back toward expert habits.

## Prior work

Lit verdict: **partly done.** A post-hoc projection of the imagined state onto real embeddings at every rollout step inside the CEM planner of a frozen JEPA was not found in a few searches. Closest (IDs verified by the prior-work checker, 2026-12-18):

- **Drift-JEPA** ([2612.22331](https://arxiv.org/abs/2612.22331), Dec 2026). Same problem ("leaves the encoder manifold"), fixed at training time with recovery training.
- **MEND** ([2609.39182](https://arxiv.org/abs/2609.39182)). A denoising-score network on a frozen latent world model, correcting one step at inference, no planning. Close to our `dae`.
- **ReKAP** ([2612.00711](https://arxiv.org/abs/2612.00711)). A frozen world model plus a fitted residual corrector fed back into the rollout, for Franka planning. Close to our `resid`.
- **Planning with distances along the latent manifold** ([2610.25013](https://arxiv.org/abs/2610.25013)). Frozen LeWM, kNN graph; changes only the terminal cost.
- **Latent Projection** ([2610.26979](https://arxiv.org/abs/2610.26979)). Projects the cost, not the states.
- **Boney et al.** ([1903.11981](https://arxiv.org/abs/1903.11981)). A DAE penalty keeps the trajectory optimizer near the data.
- **Self-correcting models**: Talvitie (AAAI 2017) and DaD (Venkatraman et al., 2015). Training time.
- **Episodic Kernel Repulsion** ([2611.22470](https://arxiv.org/abs/2611.22470)). A test-time memory of observed latents.
- **Knowing When to Stop Thinking** ([2610.28011](https://arxiv.org/abs/2610.28011)). The kNN-penalty warning above.
- **MemWM** ([2610.19683](https://arxiv.org/abs/2610.19683)).

TODO (lead): position against these after the first results; no novelty claim before the Phase 0 related-work check.

## How to run (eval box)

```bash
RUN=/scratch/outputs/cube-sigreg-idm-s2
python scripts/snapback_fit.py --run $RUN --kind knn      # ~2-5 min (encodes 50k frames)
python scripts/snapback_fit.py --run $RUN --kind dae      # + ~1 min training
python scripts/snapback_fit.py --run $RUN --kind resid    # + clip encoding and two training rounds, ~10-20 min
# the plain eval of the same checkpoint must exist in the same --out folder (it usually does)
for k in knn dae resid; do python scripts/eval_run.py --run $RUN --snapback $k --probe-readers none; done
python scripts/eval_summary.py results/phase3/eval/ > results/phase3/eval/summary.md
```

`--probe-readers none` skips the slow probe readers (they cannot change; health values are still computed and the summary checks they equal the source's). Each snap eval costs about one plain drift + planning pass plus 10–20%.

## Result

_Not run yet._
