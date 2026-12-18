# jepa-research

Research on **collapse and lossy representations in JEPA-style world models**.

The question: a JEPA world model compresses each frame into a latent (a vector of "slots") and learns to predict future latents. Anti-collapse regularizers like SIGReg keep the slots *spread out*, but nothing forces them to be *useful*. We test **Slot-Usefulness Regularization (SUR)**: every slot must measurably affect the predicted future (a floor), and no slot's effect may grow along the imagined rollout (a ceiling). SIGReg alone is the bar to beat.

Full plan: [`docs/brief.md`](docs/brief.md).

## Status

Phase 0: setup (in progress).

## Layout

```
docs/brief.md            the experiment brief
third_party/le-wm        LeWorldModel, official code (MIT), git submodule pinned to 8edfeb3
src/jepa_research/       our code: envs, regularizers, metrics, training
configs/                 one YAML per experiment setting
scripts/                 sweeps & reports
results/                 tables & plots (raw logs are gitignored)
```

## Setup

```bash
git clone --recurse-submodules https://github.com/calebwang26/jepa-research.git
cd jepa-research
uv sync            # creates .venv with Python 3.10 (required by LeWM's stack)
```

Already have a clone, or working in a new `git worktree`? Fetch LeWM first, or imports and tests fail: `git submodule update --init`.

## Training

```bash
uv run python -m jepa_research.train configs/cube.yaml                          # LeWM baseline (sigreg)
uv run python -m jepa_research.train configs/cube.yaml aux_loss=idm seed=1      # + inverse dynamics
uv run python -m jepa_research.train configs/smoke.yaml                         # 3 steps on CPU, plumbing check
```

Arguments apply left to right on top of `configs/base.yaml`: a `.yaml` file is merged, `key=value` overrides one setting.
Switches: `anti_collapse` = `none | ema_target | vicreg | sigreg`, `aux_loss` = `none | idm | bc`, `sur.enabled`, `evo.enabled` (needs `aux_loss=idm`).
Each run writes `outputs/<env>-<anti_collapse>-<aux_loss>-s<seed>/`: `train.csv`, `val.csv`, `config.yaml`, `meta.json` (code versions), `summary.yaml`, and `checkpoints/` (LeWM-format `weights_epoch_N.pt` + `config.json`, plus `resume.pt`). A rerun with the same name resumes. wandb: `wandb.enabled=true`, with the key in `WANDB_API_KEY` or `~/.netrc` (never in a config).

The loop is plain PyTorch (`src/jepa_research/train.py`) around LeWM's own model, SIGReg and data code. `tests/test_parity.py` trains the same steps through LeWM's Lightning code and ours and requires identical losses, learning rates and weights. New loss terms (SUR) plug in as a `LossTerm` (`src/jepa_research/regularizers/base.py`).

Is the IDM judge good enough for evo? `uv run python scripts/evo_report.py outputs/<run>` prints its R² over training and, for evo runs, a summary of the resets. It only reads the run's CSV files, so it works on a live run.

Fast Cube loading: rewrite the data file once with `uv run python scripts/rechunk_h5.py SRC.h5 DST.h5` (pixels stored one frame per chunk; Cube: 74 GB, 9 min on a c6id.4xlarge), then point `data.dataset.name` at DST. The default reader (`data.reader=frames`) reads only the frames a clip uses and normalizes images on the GPU; `tests/test_frame_reader.py` checks it against LeWM's reader item by item.

## Related work (Phase 0 check, 2026-12-16)

No paper found that does SUR (per-slot floor on effect on the predicted future + growth ceiling + measured thresholds). Closest: *Sensitivity Shaping* (2606.14585), with a hinge floor on the action Jacobian. Most important: *Strohm et al. 2610.03137* shows LeWM losing small object positions when little of the frame moves, and fixes it with an inverse-dynamics loss. That becomes a baseline SUR must beat. Details: [`docs/related-work.md`](docs/related-work.md).

## Base code

- LeWorldModel (Maes, Le Lidec, Scieur, LeCun, Balestriero, 2026): [paper](https://arxiv.org/abs/2603.19312), [code](https://github.com/lucas-maes/le-wm), MIT license.
- LeJEPA / SIGReg (Balestriero & LeCun, 2025): [paper](https://arxiv.org/abs/2511.08544), [code](https://github.com/rbalestr-lab/lejepa).

---

## Decision log

- **2026-12-16** Brief created. GO/NO-GO gate after headroom check; SIGReg is the baseline to beat; thresholds measured, not learned; persistence allowed, amplification penalized.
- **2026-12-16** Base codebase: official LeWM (`lucas-maes/le-wm`), pinned as a submodule at commit `8edfeb3`. Reason: small, trains on one GPU, ships pretrained checkpoints and datasets for Two-Room / PushT / Reacher / Cube.
- **2026-12-16** Environments: Two-Room + PushT (from LeWM) + our own cue-memory task built on Two-Room. Reacher and Cube skipped for now (3D physics, slower, not needed for the question yet).
- **2026-12-16** Train from scratch. SUR is a training rule, so baseline and SUR runs must start from the same random init and data. Pretrained LeWM checkpoints are used only for (a) Phase 1 headroom probes and (b) checking that our retrained baseline matches the published one. Fine-tuning a pretrained model with SUR is an optional later side experiment.
- **2026-12-16** Memory design. LeWM's encoder sees one frame at a time and its predictor looks back only `history_size: 3` frames (confirmed in `config/train/lewm.yaml`), so a cue shown at step 0 has nowhere to live 50 steps later. Phase 1: lengthen the predictor's look-back window. Phase 4: optionally add a recurrent state.
- **2026-12-16** Cue task scoring. LeWM plans toward a goal *image*, which would reveal the correct door and make memory unnecessary. So on the cue task, memory is measured with probes and cue-dependent imagined rollouts, not planner success. Planning success is measured on Two-Room and PushT.
- **2026-12-16** Logging: wandb for live views of AWS runs, with every metric also written to CSV as a backup that doesn't depend on any outside service.
- **2026-12-16** Compute: AWS (credits). Training runs go to GPU instances; the Mac (M1 Pro, no CUDA) is for code, tests and small inference jobs.
- **2026-12-16** Related-work check done (~1 h, not exhaustive): no existing SUR. Brief reference 2608.23526 is mis-described (it's about correcting a learned invariant); the intended paper is unidentified. No novelty claims until a fuller check before any write-up.
- **2026-12-16** Add **LeWM + inverse dynamics (IDM)** (Strohm et al., 2610.03137) as a baseline alongside SIGReg. It's a simpler published fix for the same symptom; SUR must beat it to be worth anything. Config: `aux_loss: idm`, separate from `anti_collapse`. Their settings: 3-layer MLP head (width 256), weights (λ_sigreg, α_inv, α_pid) = (0.09, 1, 1).
- **2026-12-16** Add **SLIM** (Strohm et al.) as a small-details benchmark. No code or data is released ("will be released"), so we **reimplement it from the paper**: pymunk, 224×224, 14 px pusher, 15 px objects, 4 tiers, 10k × 200-step episodes from a goal-blind primitive policy, frameskip 5. Our numbers are therefore *not* directly comparable to theirs. If they release code, we switch to it. Unclear details (object shapes, tier templates, policy parameters) are logged as our own choices when we build it.
- **2026-12-16** We never compare against other papers' numbers. Every method runs on the same environments, data and seeds, trained by us. Published results (e.g. "plain LeWM fails on SLIM, IDM fixes it") serve only as sanity checks that our test environments are hard in the right way. Our SLIM rebuild is called **"SLIM-style"**: faithful where the paper is clear, our own choices where it's vague.
- **2026-12-16** Main comparison is a **2×2 grid** with SIGReg always on: {no IDM, IDM} × {no SUR, SUR}. The headline question is SUR vs IDM; "SIGReg + IDM + SUR" is the bonus cell. Rationale: IDM forces notes to keep *what actions affect*; SUR forces *every slot* to matter and not snowball. They may complement each other (IDM can't help the cue task, since the cue is unrelated to actions) or conflict (IDM raises action sensitivity, SUR caps growth). The "alone" cells are needed to tell which part deserves credit. Cost: 4 env × 4 settings × 3 seeds = 48 runs.
- **2026-12-16** Phase 1 order changed: run the metrics on the *published* checkpoints first (no training needed), before building the training harness.
- **2026-12-16** Pinned `transformers<5`: the published LeWM weights use the 4.x ViT layer names. Added `hdf5plugin`: the recordings are Blosc-compressed.
- **2026-12-16** Probes are split by episode, always reported with a shuffled-label control and an untrained-network control. Near-constant target columns (>99% one value) are skipped, since they give meaningless R² = 1.
- **2026-12-16** Two-Room headroom: **healthy** (position R² ≈ 0.99, rank 115/192, no dead slots, 98.6% of z explained by agent position). The target isn't drawn in Two-Room frames, so it can't be in the note. Two-Room stays as an easy control environment, not a test of SUR.
- **2026-12-16** AWS setup: IAM user `jepa-research-agent` (profile `jepa`, us-west-2, EC2 + `jepa-research-*` S3 only); budget `jepa-research-monthly` $300 on tag `Project=jepa-research`, before credits. Every instance is tagged and terminates itself after 3 h. SSH key `~/.ssh/jepa-research.pem`; SSH allowed only from the owner's IP. On 2026-12-16 no g6 (L4) capacity existed anywhere in us-west-2, so we fell back to g5.xlarge (A10G, ~$1.01/h).
- **2026-12-16** PushT headroom (published model): positions R² 0.94–0.98, block angle ~0.91, but agent velocity (~0.6) and block rotation (~0.68) are weaker. The angle is more readable below the projector (CLS) than in the planner's note z. Rank 116/192, no dead slots. **Borderline, not a clear GO.** The reverse probe (56% of z explained by state) is a kNN lower bound, not a finding.
- **2026-12-16** Phase 1 on published models: no large headroom on Two-Room or PushT. The GO/NO-GO decision moves to the SLIM-style task and the cue task, both of which need our own training. AWS images: run with `env -u LD_LIBRARY_PATH` (the DLAMI's system cuDNN clashes with PyTorch's bundled one).
- **2026-12-16** Environments changed: use existing open benchmarks instead of building our own. A search turned up open environments where the failures are documented. Building our own tasks would have cost time and given numbers nobody else can check.
  - **Main environment: OGBench Cube** (simulated UR5e arm, MuJoCo physics), moving from single to double to triple cubes as failures grow. LeWM itself only reaches ~74% here (a third-party rerun got 70.7%).
  - **Memory environment: MIKASA-Robo** (ICLR 2026, MIT license, ManiSkill3 + Franka Panda). Its cue-then-act tasks (RememberColor, ShellGame) replace our planned cue task. Datasets are on HuggingFace: `avanturist/mikasa-robo`, 1,000 episodes per task, 4–12 GB each.
  - **Dropped:** SLIM-style (no code released) and our own Two-Room cue task. FetchPush is also out: it's the least lifelike option, and Cube covers small objects better.
  - **Kept:** Two-Room and PushT, as easy control environments.
  - **Later phase:** a transfer check on real robot video (e.g. DROID or BridgeData), measuring only what real data has labels for (robot state, prediction drift).
  - Why simulation for the main results: only simulators give the true object state, which every probe needs.
- **2026-12-16** Watch-out on training data: the published Cube data (`quentinll/lewm-cube`, `cube_single_expert`, 46 GB) and the MIKASA-Robo data were both recorded by expert agents. A model trained only on near-perfect behavior may predict poorly after the unusual actions the planner tries. If this matters, we record extra noisy episodes in simulation.
- **2026-12-16** Cube headroom (published model): positions, gripper opening and cube velocity are well kept (R² 0.83–0.99), but **rotation is missing**. Cube yaw isn't readable by linear, kNN or tree probes (best ≈ 0.18–0.37); gripper yaw is half readable. Rotation is weak in CLS too, so it's lost in the encoder (P3), not the projector. **First real GO signal.** Next: check whether planner failures line up with gripper–cube misalignment before committing to the full grid.
- **2026-12-16** MIKASA-Robo RememberColor3 inspected: 1,000 × 60-step episodes; two 128 px cameras (front and wrist); 8-dim actions; no simulator state saved (cue colour is recoverable from pixels). The cue gap is only 5 steps, shorter than LeWM's 3-step × frameskip-5 look-back, so **RememberColor won't stress memory**. Check ShellGame / ChainOfColors / SeqOfColors / TakeItBack gap lengths before choosing. True object state would need re-recording with the shipped expert agents.
- **2026-12-16** Training harness: a **plain PyTorch loop** instead of LeWM's Hydra + Lightning + stable_pretraining stack. Reason: one readable file, and later phases (EMA target, SUR's JVP and λ updates) need visible hooks inside the step. It reuses LeWM's model, SIGReg, preprocessing and dataset code unchanged. Protection against drifting from LeWM: `tests/test_parity.py` runs LeWM's real `lejepa_forward` through stable_pretraining + Lightning, with settings read from LeWM's own config file, next to our loop from the same weights and batches, in bf16 and fp32, and requires equal losses, learning rates and weights. We broke it on purpose (clip, weight decay, lr, warmup, SIGReg weight/knots, precision) and each break was caught.
- **2026-12-16** What LeWM's training actually does, found by reading the libraries (not visible in LeWM's config):
  - The lr schedule is stepped **every batch**, although the config says `interval: epoch`. Linear warmup from **0** over the first 1% of steps, then cosine to 0. So the very first step has lr 0.
  - Gradient clipping at norm 1.0 *is* applied: Lightning refuses it in manual-optimization mode, so `spt.Manager` moves it to its own field and clips itself.
  - `precision: bf16` means Lightning's `bf16-mixed`: bf16 autocast for the forward pass, fp32 weights, no gradient scaler.
  - AdamW weight decay applies to all parameters (biases and norms included).
- **2026-12-16** Train/val split **by episode**, not LeWM's random clip split: neighbouring clips share 3 of 4 frames, so a random clip split leaks training data into validation. `data_seed` (fixed for every run) picks the split; `seed` (0, 1, 2…) sets init and batch order. Validation uses a fixed 8,192-clip subset. GPU determinism is off by default (`deterministic: true` for bit-exact reruns, slower).
- **2026-12-16** Epochs: 100 (LeWM's code default) as a placeholder. Strohm et al. used 30. Fix the real number after timing one Cube epoch on AWS; every method must use the same number.
- **2026-12-16** Baseline settings that are our own choices:
  - `vicreg`: VICReg's (25, 25, 1) ratios rescaled to prediction-loss weight 1, i.e. variance 1, covariance 0.04, computed per clip position and averaged, like SIGReg.
  - `ema_target`: encoder + projector copy, momentum 0.996 → 1 on a cosine (BYOL / I-JEPA), copy kept in train mode (BatchNorm batch stats, as in BYOL).
  - `idm`, checked against the paper: α_pid weights a second inverse-dynamics term on the predictor side, h(sg(z_t), ẑ_{t+1}), at the last context position; the encoder term uses all 3 consecutive pairs. Head 2D→256→256→A per the paper. Not stated in the paper, so ours: GELU, z-scored actions as targets, mean squared error (same reduction as LeWM's prediction loss).
- **2026-12-16** Extra losses plug in through one interface, `LossTerm` (`regularizers/base.py`): it receives the model plus every tensor of the forward pass (notes, predictions, actions), returns its weighted loss, gets its own parameters trained, and has an `after_step` hook. SUR will be one more `LossTerm`; thresholds must be buffers, never parameters.
- **2026-12-16** Cube planning check (published LeWM model, 200 episodes, LeWM's own protocol): 61% overall, but random actions get 45%, because 75/200 test cases need no movement. On the 125 real cases: 38% vs random 12%. With the cube already held, success drops from **80% to 15% when the goal needs the cube turned >5°**. That's consistent with rotation missing from the note, though it's a correlation (episodes that need a turn may be harder in other ways). **Phase 1 says GO on Cube.** Evaluation from now on: report success on the "cube must move" subset, and separately on the "turn needed" cases, next to the headline number. Compare checkpoints on the same episodes and seeds, never against the paper's 74%. Our script's numbers match LeWM's `eval.py` (68% vs 68–72% on the same 50 episodes) after fixing a planner-reuse bug.
- **2026-12-16** Training speed (first real-data smoke run of the harness, g5.xlarge): 1.5–2.0 s/step at batch 128, using 12.4 GB of GPU memory. Estimated ~13k steps per epoch, so roughly 5 h/epoch, which is far from LeWM's "a few hours" for a whole run. Likely limited by data loading (4 vCPUs). This must be fixed before any training sweep.
- **2026-12-16** SUR core (`regularizers/sur.py`, switch `sur.enabled`, Phase 3) built and unit-tested on CPU. Not yet trained on real data. Choices the brief leaves open, all ours:
  - The nudge goes on the **current** note (last context frame). `r_i(k) = ‖J_k[:, i]‖·σ_i / spread(F_k)`, with spread = √(Σ_d Var(F_k,d)), so both sides are L2 distances. σ_i and the spread are detached.
  - Per-slot effects come from one batched JVP over 16 random slots and 32 clips per step (cost control). The dream runs in eval mode (no dropout, frozen BatchNorm stats, like the planner), in fp32, with PyTorch's plain "math" attention (the fused kernels have no forward-mode derivative). On the real predictor the JVP matches actually nudging the dream to within ~1%.
  - Horizons {1, 2}: the dream needs a real action per step, and our 4-frame clips allow 2 steps. Longer horizons mean longer clips (Phase 4).
  - Floor `m` = the model's own 1-step error / spread, as a running average (brief 5.5). The growth ceiling `g_max` stays **off** until it is measured from the real MuJoCo simulator (next PR).
  - Penalties are averaged over the sampled slots, not summed. λ_f and λ_c start at 1 and rise by 0.01 × the mean violation per step, never going below 0.
  - Known limit: a slot whose effect is *exactly* zero gets no gradient (‖x‖ has no slope at 0). Nearly dead slots do get pushed (tested).
  - m, g_max and both λ are buffers. A test checks that training never moves them.
- **2026-12-17** SUR's growth ceiling for Cube: **g_max = 1.19**, measured from the real MuJoCo simulator (`scripts/measure_gmax.py`, `results/phase3/gmax/`). Method:
  - Record 30 runs of OGBench's scripted expert, with action noise 0.1.
  - Every 25 steps, save the full simulator state. That includes the IK solver's own copy, because the env's `set_state` alone isn't enough.
  - Nudge one of 21 state parts by 1% or 5% of its spread, replay the same actions, and compute g = r(2)/r(1) with SUR's own formula.
  - Replays of the same state are bit-identical.
  - Results: median g = 1.0 (nudges persist, they don't grow). The 95th percentile is 1.19 at 1% and 1.17 at 5%. The rare big growth comes from a cube's vertical velocity (falling).
  - We use the 95th percentile (our choice). The caveat is units: latent slots vs. physical state parts.
- **2026-12-17** Review process: Caleb directs and doesn't review diffs. The master agent chat reviews each PR, runs the full test suite and merges to main with merge commits, in stack order. PRs #1–#8 were merged this way; main passes all 49 tests.
- **2026-12-17** SUR λ update fixed. It used the hinged violation, max(0, m − r), which is never negative, so λ could only rise. It now uses the signed constraint, mean(m − r) for the floor and mean(g − g_max) for growth, the way SAC and GECO do. λ now falls when slots clear the floor with room to spare and rises when they don't, clamped at 0.
- **2026-12-17** Cube data loading was the bottleneck: 1.5–2 s/step, ~5 h/epoch. Profile on g4dn.xlarge (4 vCPU, same CPU count as g5.xlarge):
  - Pixels sit in Blosc chunks of 100 frames. A clip needs 4 frames, but LeWM's reader decompresses the 20-frame span, i.e. 1–2 whole chunks: 16 ms. CPU image transforms cost another 10 ms.
  - Loader alone, batch 128: 3.37 s with 0 workers, 1.61 s with 2, 0.96 s with 4. The 2-worker figure matches the slow run, so the GPU isn't the limit.
  - Fix, all of it ours:
    - `scripts/rechunk_h5.py` rewrites the file with one-frame chunks. Same bytes. 4-frame read: 0.40 ms cold vs 10–16 ms. The full Cube file came out at 74 GB vs 102 GB (rewritten in 9.3 min on c6id.4xlarge).
    - `data.reader=frames` (default) reads only the 4 frames a clip uses and leaves pixels uint8. `prepare_pixels` does LeWM's normalize/resize on the GPU.
    - Cube uses 4 workers (= vCPUs).
  - Parity: `tests/test_frame_reader.py` requires bit-identical raw pixels and non-pixel columns vs LeWM's reader, and image tensors within 1e-5, on fake files, a rechunked file, through DataLoader workers, and on real Two-Room. Breaking the frame index, the normalization or the antialiasing each fails it.
  - Two-Room, original chunks, M1: 3.6 → 1.8 ms/clip from the GPU move alone.
  - On T4 (no fast bf16, so not a g5 prediction), SUR made a step 24% slower.
- **2026-12-17** Second related-work check (`docs/related-work.md` §E). No JEPA paper measures or enforces usefulness *per slot*: no per-slot effect floor, rollout-growth ceiling, measured thresholds, Lagrange weights or dormant-slot reset. But at least six 2026 papers ground LeWM with an external signal (true state, actions, flow), all on Cube. So the claim we can make is the per-slot mechanism, not "grounding" itself. Plan: run the 4-arm comparison (`sigreg`, `+idm`, `+sur`, `+idm+sur`), then build "grounded SUR": per-slot fitness judged by the IDM head and a hindsight value, plus reset of unfit slots.
- **2026-12-17** Mid-epoch resume, for spot instances:
  - `resume.pt` is now also written every 15 min of wall time (`checkpoint.every_minutes`), and on SIGTERM, which is what a spot reclaim or shutdown sends. On SIGTERM the step in progress finishes, then the run saves and exits.
  - It also stores the position inside the epoch and the loss terms' own random generators (SUR's slot sampler), so a resumed run equals an uninterrupted one.
  - Training order now comes from our `EpochSampler`: one permutation per epoch, fixed by (seed, epoch). torch's RandomSampler draws from the loader's generator, and with `persistent_workers` a restarted loader draws once more than a long-running one. Every resume, even at an epoch end, would silently have changed the batch order.
  - Tests: crash mid-epoch and resume, for sigreg / sigreg+idm / ema_target / sigreg+idm+sur, and SIGTERM. Each requires bit-identical weights, loss-term state and per-step losses. Dropping the generator restore, the skip, the position restore, or making the order depend on history each fails them.
- **2026-12-17** SUR logging bug fixed before any GPU run (found by the evo worker). `sur/jvp_gap` was logged only on check steps (every 500), and the CSV logger rejects columns that appear after the first row, so SUR runs would have crashed at step 500. Now it is logged every training step (NaN when no check ran). Also: validation no longer moves SUR's state. In validation SUR only measures; it doesn't update the floor `m`, the λ weights, the check counter or the training slot sampler, and it uses the same fixed slots each time so validation numbers are comparable across epochs.
- **2026-12-17** Idea Lab started (`docs/ideas/`):
  - Caleb made the former training-harness chat the creative agent. Its job: ideas against partial collapse and for grounding, drawn from the brain and from other model families, each checked against the literature before testing.
  - First sweep: 11 ideas. Open or partly done: neurogenesis (slot recycling), weighting by real surprise, a foveal "look where you act" view, blur-to-sharp curriculum, grounding on real planning success. The rest are already done or folded into SUR.
  - Kept in the repo because the Notion workspace hit its free block limit.
- **2026-12-17** SUR's floor `m` corrected before any SUR training (found by the evo worker, checked by the master). The first version compared ONE slot's effect with the model's WHOLE prediction error (about 0.25 of the spread on a trained LeWM). But the slots share one budget: for independent slots the squared effects add up to about 1, so a typical slot's effect is 1/√192 ≈ 0.072. No model could ever put all 192 slots above 0.25; the penalty weight would have climbed forever and pushed the dream toward jitter. New floor: `m = m_scale × (error / spread) / √D`, i.e. a slot matters if its effect is at least its *equal share* of the noise. `m_scale = 1` (ours) is always reachable. Toy check: 192 slots, three weight scales, mean effect 0.072 and squared effects summing to 1.00 every time.
- **2026-12-17** Evo, the "evolution version" of SUR (`regularizers/evo.py`, switch `evo.enabled`, off by default, needs `aux_loss=idm`). Built and tested on CPU; **not yet trained on real data**, so we don't know whether it helps.
  - **Why:** SUR judges a slot by the model's own next note, so the model marks its own homework. Evo uses an outside judge: the IDM head, which must guess the action the robot really took.
  - **Fitness:** nudge slot i by one typical amount and see how far the judge's guess moves, in units of the action's spread. z_t and z_{t+1} are nudged separately and the larger effect counts, because an action usually shows up as a *change* between the two notes and a joint nudge would cancel out. Fitness is a measurement, not a loss: with a gradient, the judge could raise it by overreacting to junk slots.
  - **Selection:** unfit = running fitness below 0.5 × (judge's error / action spread) / √192 for 2,000 steps in a row. That is half of one slot's even share of the judge's error. In simulation (40 of 192 slots carry the action), every useless slot fell below it at every noise level. The cost: with a weak judge (~30% explained), some weakly useful slots fell below it too.
  - **Why 0.5 here but 1.0 for SUR's floor:** the two mistakes cost different amounts. SUR only nudges a weak slot, so a wrong call is cheap. Evo erases it, so it needs stronger evidence. On the published Two-Room notes, 0.5 marks 66 of 192 slots unfit; 1.0 would mark 165. (0.25 marks 5, 0.75 marks 132: the count is sensitive to this setting.)
  - **Gate:** an untrained judge ignores every slot, so everything would look unfit. Nothing counts until the judge explains 20% of the action variance.
  - **Reset:** new random weights write the slot, scaled to mean 0 and a typical spread so SIGReg's picture stays intact. The weights that read it start at 0, its prediction starts at "guess the average", and AdamW's memory is cleared for exactly those entries.
  - **Surprise:** LeWM's predictor has no input layer (input and hidden size are both 192). Slot i *is* channel i, which all 6 blocks also use as scratch space. We zero only the first block's readers. On the published Two-Room model, one reset raised the error on the other slots by about 1–2% whichever way we did it. With 16 at once, zeroing every reader was worst (0.122 vs 0.089; baseline 0.070).
  - **Limits on resets (our choices):** at most 2 every 500 steps, 5,000 safe steps for a reborn slot, none in the last 30% of training because the learning rate is fading.
  - **Real-model check:** on frozen notes of the published Two-Room model, about 60 of 192 slots count as unfit. Fitness falls off smoothly, with no clear gap, so the exact cutoff is a judgement call. The judge explained only ~24% of the action variance there, close to the 20% gate: on Cube, check `evo/judge_skill` first, or evo may never act.
  - **Known risk:** the judge only knows about actions. A slot holding something real but unrelated to actions (a resting cube, a memory cue) looks unfit and can be evicted. Also, an overfit judge makes every slot look fit, and the skill gate can't see that because it is measured on training batches.
  - Whether dormant units *cause* lost plasticity or are only a symptom is still open (survey 2411.04832), so a low fitness alone doesn't prove a reset will help.
  - **Cost:** 7.5 ms per step vs ~3,900 ms for SUR (real model size, CPU, the extra term alone). GPU cost not measured.
  - New hook `LossTerm.edit_weights(ctx)`: gives a term the optimizer after each step. Every reset is a row in `evo_events.csv`. Design checks: `scripts/evo_design/`.
- **2026-12-17** I02 "real surprise" switch (`surprise.enabled`, off by default, `src/jepa_research/surprise.py`):
  - Each clip's prediction loss is weighted by how much the cube really moved: `1 + 4 * min(score / 90th percentile, 1)`, renormalized to mean 1 per batch. The cube's pose comes from the simulator's record and is used for weights only.
  - Why reality and not the model's own error (Curious Replay): a model that ignores the cube is never surprised by the cube.
  - SIGReg is unweighted. `pred_loss` is still logged unweighted, for comparability.
  - Tests (`tests/test_surprise.py`): episode boundaries, quaternion sign, the weight formula, item/weight alignment through both readers, off by default, and that the trained loss really is the weighted one. Four planted bugs were each caught.
  - Proposed arm: `sigreg + rs` (and `sigreg + idm + rs`), on the same protocol as the baselines.
- **2026-12-17** I02 pre-check on the full Cube file:
  - The cube's position changes > 1 cm in 61.6% of clips, so path-length weights barely separate clips.
  - It turns > 20° in only 8.2% of clips, and rotation is what LeWM drops.
  - So the Cube setting weights by **rotation only**. The switch stays off by default.
- **2026-12-17** First real training runs (g5.xlarge, A10G). With the loading fix, a step takes **0.333 s** at batch 128 (was 1.5–2.0 s), the GPU sits at 100%, and one Cube epoch (~12,800 steps) takes ~71 min. Run length for the comparison: **5 epochs for every arm** (~64k steps, ~6 h, roughly $3–5 per run on spot); PSG-JEPA also reports LeWM at 5 epochs. Arms: `sigreg`, `sigreg+idm`, `sigreg+sur`, `sigreg+idm+sur`, seed 0 first, seeds 1–2 once each arm looks sane; `+evo` and `+idm+rs` join after. Launch tooling: `scripts/aws/train.sh` (one run per box: data from the snapshot of the rechunked file, code = local git HEAD, resumable) and `scripts/aws/watch.sh` (pulls checkpoints every 10 min, relaunches after a spot reclaim, terminates boxes when done). Rechunked Cube data: EBS snapshot `snap-0561d09909842cfe2` (us-west-2). Lessons: the Deep Learning AMI mounts the local NVMe itself at `/opt/dlami/nvme`; its `LD_LIBRARY_PATH` must be unset or torch's cuDNN fails to load; a volume restored from a snapshot reads slowly at first (fast snapshot restore fixes that but costs $0.75/h per zone, so it's off).
- **2026-12-17** Evo's dream veto (`evo.dream_veto`, off by default, run name `-evoveto`). It covers evo's biggest known risk: the judge only knows about actions, so it could erase a slot that tracks a resting cube.
  - **Rule:** an unfit slot is reset only if the dream doesn't use it either. "Use" is SUR's own r_i, one step ahead, on the current batch. The bar is 0.5 × one slot's equal share of the model's error: half of SUR's floor, because wrongly sparing a slot is cheap and wrongly erasing one isn't.
  - A spared slot starts its 2,000-step patience again, so it gets re-examined, not a free pass. Spared slots don't use up the reset cap. Every decision is a row in `evo_events.csv` (`action` = reset or spared).
  - **Does it still reset anything?** On the published Two-Room model, yes: of 66 slots the judge calls unfit, 22–27 are also unused by the dream (four batches, `scripts/evo_design/veto_overlap.py`). With the bar at SUR's full floor it would be 47–51.
  - **Run it without SUR's floor** (`sur.enabled=false`, or `sur.m=0` to keep only the growth ceiling). The floor pushes the dream to use every slot, so the veto would tend to block every reset. The code warns about this combination.
  - **Trade-off:** the veto is the model's own opinion again. Junk that the dream happens to use is kept.
  - Tested with planted slots: the judge ignores two, the dream uses one of them. Without the veto both are erased; with it only the unused one. Not yet trained on real data.
- **2026-12-17** SUR's floor penalty made scale-free after the first hour of real training showed it was inert (found by the evo worker from the live logs, confirmed by the master). With the per-slot floor `m ≈ 0.03`, the old penalty `(m − r)²` was about 1e-5 next to a prediction loss of 0.1 (0.003% of the total), and the `+sur` run was tracking its baseline to within 0.0007. A null result from that would have meant "the penalty was tiny", not "SUR doesn't work". New penalty: `max(0, 1 − r/m)²`, the shortfall as a *fraction* of the floor (1 = dead slot). The weight update uses the same fraction, bounded to [−1, 1] per slot so one very strong slot cannot hide more than one dead one, with `lambda_lr` lowered 0.01 → 0.001 because that signal is ~30x larger than before (our choice, not tuned). The old form stays available as `sur.floor: absolute`. All `+sur` runs were restarted with the new form about an hour in; the first hour of the old `idm+sur` run is kept as evidence in `results/phase3/sur_v1_inert/`. Also seen: the growth ceiling never binds on Cube so far (mean growth 0.5–1.0, limit 1.19), so its weight sits at 0.
- **2026-12-17** Resume on a GPU crashed (`RNG state must be a torch.ByteTensor`): loading `resume.pt` with `map_location=cuda` moved the saved random-generator states to the GPU, and generators only accept CPU states. The resume tests run on CPU so they could not see it. Found when restarting a run on a real box; fixed by moving the states back to CPU. Until this fix, no spot run could have survived a reclaim.
- **2026-12-17** SUR's floor weight `lambda_f` now uses a **leaky hinge** (`sur.floor_lambda: leaky`, the new default; approved by Caleb). Found by the master in the first finished SUR runs, measured by the evo worker.
  - **Problem:** under the old signed rule, `lambda_f` reached 0 at step 4,300 (cube-sigreg-idm-sur-s0) and 2,950 (cube-sigreg-none-sur-s1) of ~64k and never came back. Most slots sit at 1.4–2× the floor, and each counted −1, cancelling the weak slots. After the weight hit 0, the share of slots below the floor rose from 6% to 24–30% (5k-step bins, idm run).
  - **Rule now:** `lambda_f ← max(0, (1 − leak)·lambda_f + floor_lr·v)`, with `v` = the average shortfall of the slots *below* the floor, `mean max(0, 1 − r/m)`. Only weak slots count, so strong ones can't hide them. The leak keeps it from growing forever: it settles at `floor_lr·v/leak`, at most 10, and falls to 0 once no slot is short. `floor_lr = 0.01`, `leak = 1e-3` (memory ~1,000 steps).
  - **Expected size:** replaying the rule on the idm run's logged shortfall gives about 0.15–0.8 during steps 10k–20k, falling to about 0.05–0.15 by 60k. That is an estimate: the replay ignores the weight's own push-back on the slots.
  - The growth weight `lambda_c` keeps the signed rule: no slot came near `g_max`, so its 0 was correct. `floor_lambda: signed` reproduces runs made before this change.
  - Tests: the old rule's weight goes to 0 with 2 of 8 slots dead and the new one stays up; the weight settles at `floor_lr·v/leak` and never exceeds the cap. Two deliberate breaks of the new rule were both caught.
- **2026-12-17** The overnight fleet lost 14 of 16 runs. The laptop rebooted at 11:42 UTC, which killed the scripts that copied results off the boxes; the boxes kept training, then ended with their outputs only on local NVMe. Saved: `none-s0`, `none-sur-s1` (complete) and `idm-sur-s0`. (`none-s0` was caught inside the 5-minute login lockout before its shutdown timer; an EC2 reboot cancelled the shutdown.) The rest resume from the last local `resume.pt` (steps 3.5k-12.5k). Changes: each box copies its outputs every 5 min to a root EBS disk that outlives it; the watcher refuses to retrain over a leftover disk it has not seen; `scripts/aws/supervise.sh` runs one detached launcher + watcher per run.
- **2026-12-17** Observation, not yet acted on: in both long SUR runs the self-tuned weights reach 0 early and stay there (`lambda_f` after step ~2,900 / ~4,250, `lambda_c` after ~5,000 / ~6,300, of 63,980). SUR is therefore off for about 90% of training. In `idm-sur-s0` some sampled slots (6-31% at the rows checked) are still below the floor at that point. Likely cause: the update signal is a mean over slots, so slots above the floor cancel the weak ones. The current `+sur` arms therefore test SUR as an early nudge only. They are finished as planned; the floor-only and ceiling-only ablations are on hold until the update rule is settled.
- **2026-12-17** **Evo with a detached judge** (`evo.detach_judge`, off by default, run name `-evodj`). Asked for by the master after the Two-Room check.
  - **Why:** with IDM training the encoder, no slot stayed unfit by the judge's measure. That was 0 of 192 at the end on both Cube (cube-sigreg-idm-evo-s0) and Two-Room (tworoom-sigreg-idm-evo-s0, measure-only, 10k steps). So IDM's gradient already does evo's job, and evo had nothing left to fix. The published Two-Room model, trained without IDM, had 66/192 unfit.
  - **What it tests:** Caleb's actual idea, selection instead of gradient. Evo trains its own IDM-shaped judge on stop-gradient notes. The judge learns to read the notes but never pushes on them. Evo then resets the slots this judge finds useless, on plain SIGReg (`aux_loss=none`).
  - **Isolation, tested:**
    - The encoder gets exactly zero gradient from the judge.
    - The judge is clipped as its own gradient-norm group (`LossTerm.isolated_params`), so it can't shrink the model's step either.
    - Its init uses its own RNG.
    - With resets off, the model's weights are bit-identical to plain SIGReg.
    - Removing the gradient block, or the separate clip, makes a test fail.
  - In this mode evo's loss is the judge's own training loss, logged as `evo/judge_loss` (same scale as `idm/enc_loss`). `evo_report.py` reads it.
  - **Risk:** the judge only gates selection if it explains ≥ 20% of the action (R²). On notes not shaped by IDM, that isn't guaranteed. A head fitted to the published Two-Room notes reached about 0.24. If it stays under 0.2, evo stays idle; the first hour's `evo_report.py` shows it.
- **2026-12-17** **Competitive evo** (asked for by the master; Caleb: "test it"). Three parts, each off by default (`evo.fitness=unique`, `evo.select=rank`, `evo.rebirth=residual`; any of them → run name `-evocomp`, `-evodjcomp`). Existing arms are bit-identical: no new state unless a part is on.
  - **Unique fitness:** the share of the action that *only* slot i explains. It is how much worse the best (ridge) linear readout of the action from all slots in both notes gets when slot i is removed and the readout is refit. Exact and in closed form for all 192 slots at once, from running second moments; about 2 ms per step on CPU. Two copies of one useful slot each score about 0.
    - **Deviation from the request**, which said "remove slot i from the judge": a *fixed* judge that reads both copies loses half its signal when one goes, so both copies would look useful. Redundancy only shows when the readout is refit. A test checks both behaviours.
    - The judge still gates selection (R² ≥ 0.2) and defines the residual a reborn slot is aimed at.
  - **Rank selection:** every `period` steps, replace the `rank_k` least-fit slots, with no absolute bar.
    - It starts only once the R² gate has been open for `patience` steps, skips slots in cooldown, and stops at 70% of training. The dream veto still applies.
    - Defaults: `period` 1000, `rank_k` 2. With cooldown 5000, at most ~10 slots (5%) are newborn at once. Over a 64k-step run, up to ~88 resets.
  - **Residual rebirth:** a reborn slot's write weights point along the projector-input direction whose change between frames best explains what the judge still gets wrong. That is the top singular vector of cov(ΔH, a − â) on the whole current batch.
    - The j-th slot reborn in a round gets the j-th direction. Each reset logs its rank, the number of candidates, and its largest |cos| to existing slots.
  - **Tests:**
    - unique fitness = brute-force refit (exact)
    - copies score ~0, while the fixed-judge version scores them > 0.1
    - running moments unbiased from the first batch
    - rank order, grace, cooldown and gate
    - on synthetic data the residual direction recovers a missing feature (|cos| > 0.95)
    - the reborn row is that direction at the median slot std
    - full runs and resume with the IDM judge and the detached judge
    - 5 deliberate breaks all caught
  - **Prior art (no novelty claim):** Continual Backprop (Dohare et al.), ReDo (Sokar et al. 2023, arXiv 2302.12902), GradMax (Evci et al. 2022), SAE dead-latent resampling (Bricken et al. 2023, "Towards Monosemanticity"), VQ-VAE codebook resets, and dictionary-learning atom replacement (e.g. K-SVD). Nearest JEPA work, per the master's literature check: Plastic-JEPA, which gates dimensions instead of replacing them. Paper IDs beyond ReDo still to be added by whoever owns the related-work check.
- **2026-12-17** **`sur.detach_notes`** (master's request, after fixed SUR cut z_eff_rank by about a third at epoch 1: 42–45 vs 64–71 for the no-SUR twins).
  - With it on, SUR's gradient stops at the notes. Only the predictor and action encoder are pushed to use every slot; the image encoder cannot reshape the notes to satisfy SUR. Off by default; run name `-surpred`.
  - Test: the encoder and projector get exactly zero gradient from SUR with the flag, and nonzero without it. Thresholds stay gradient-free buffers. A deliberate break (no detach) is caught.
  - If rank recovers in this arm, SUR's encoder path caused the drop.
  - Also: `train.csv` gets `z_eff_rank_batch` on every logged row: the effective rank of the current batch's notes, so rank can be watched during training. It reads lower than val's `z_eff_rank` (fewer, correlated frames), so compare runs with each other, not with val.
- **2026-12-17** **Resumed runs survive new log columns.** A reclaimed spot box resumes with whatever is on main at that moment. Since #35 added `z_eff_rank_batch`, any run started before #35 and resumed after it would have crashed on its first log row: the logger refused columns missing from the existing header. Now, when appending to a file an older version started, the logger drops the new columns with one warning. A file this run started still refuses late columns, which catches real bugs.
- **2026-12-17** **Span rebirth + oldest-first selection** (option A, master's go). `evo.select=oldest evo.rebirth=span` → run name `-evospan` / `-evodjspan`. Off by default.
  - **Why:** on real notes every slot is about 99.9% rebuilt from the others, so per-slot fitness has no stable ranking. On the Two-Room checkpoint, the split-half rank correlation of unique fitness was 0.14. Selection is therefore plain round robin, oldest rebirth first, and the effort goes into what the new slot adds.
  - **Span rebirth:** like residual rebirth (aimed at what the judge gets wrong), but the new note must be uncorrelated with the top principal directions (99% of variance) of the other slots: a new axis instead of a re-blend.
  - **Measured honestly:** the direction is fit on half the batch's clips, and every per-round number is measured on the other half: effective rank, PCs for 99% before and after, and the new slot's out-of-span share. `followup` steps (1000) after each rebirth, a follow-up event re-measures the share on a new batch. `train.csv` logs `z_pcs99_batch`.
  - **Finding before launch** (Two-Room idm-evo-s0 checkpoint; batches of 128 clips; fit on 64, measured on the other 64 and on two other batches):
    - A span-reborn slot's variance is 24–42% outside the others' span on unseen frames. It is 100% only on the frames it was fit on. Plain residual rebirth gives 1–2%.
    - Tracking of the residual is about the same (corr 0.19–0.20 vs 0.21).
    - Restricting the search to well-measured directions of the projector's input didn't help, because that input itself has only about 40 directions at 99% of its variance (notes: 24).
    - So the notes' low rank largely reflects the encoder: rewiring the last layer can add only a partial new axis. A full new axis needs the encoder to learn new features, which the reborn slot can at best invite through its gradient.
  - **Tests:**
    - on synthetic data, the new axis is still new on unseen data (> 0.95), and the plain residual direction is not (< 0.5)
    - "no room" is reported when the other slots fill the sample space (tiny batches), falling back to plain residual rebirth with `span_k = -1`
    - PC count and out-of-span share on known cases
    - round-robin order, grace, cooldown, and no repeat before the round comes around
    - full runs with both judges: every reborn slot gets its follow-up
    - report lines; resume
    - 4 deliberate breaks, all caught
- **2026-12-18** **Direction: from judging slots to grounded teachers on fixed blocks (I13 "streams").** Caleb asked for a literature survey of brain mechanisms for sorting useful from useless information and a JEPA design built on it. Report: `docs/research/brain-inspired-jepa-encoder-signals.md`; design: `docs/ideas/I13-streams.md`; build brief: `docs/worker-briefs/streams.md`.
  - **Why the change:** on real notes every slot is rebuilt from the other 191 (R² > 0.99) with no copy pairs, so per-slot fitness (SUR, Evo) ranks an arbitrary basis; Evo on top of IDM made 42 resets with no measurable change; fixed SUR lowers note rank by about a third. The one signal that brought rotation in was grounded in the real world (the action head), in a run not yet confirmed by clean seeds.
  - **What the survey changed:**
    - The cube-rotation gap is in LeWM's own probe table (block yaw r = 0.062), and Ren … LeCun (arXiv 2611.35007) study the same failure. It is a known property of the method, not our discovery.
    - **Cube planning success checks position only.** `plan/turn_needed/success` does not show the cube was turned. The eval gets a pose-aware success (within 4 cm and turned to the goal angle); rotation claims rest on the yaw readers and that measure.
    - The IDM paper we use as a baseline (Strohm et al. 2610.03137) reports no difference on OGBench cube-single in its own protocol. Our clean `sigreg + idm` seeds decide what we see.
    - On expert-only data an inverse model can reduce to imitation (ACRO, Lemma B.1), so `sigreg + bc` (action from one frame) is added as a control.
  - **Plan:** S1 `bc` control; S2 persistence block (variance-normalised slowness on a reserved 1/8 of the note); S3 progress block (hindsight temporal ranking); S4 both with IDM; S5 sleep phase on finished checkpoints; S6 a gate driven by the grounded heads' error, only if the oracle arm `cube-sigreg-idm-rs-s0` helps. One seed each first; three seeds only for what improves rotation readers or pose-aware success without worse drift.
  - **No further SUR or slot-evolution variants** beyond the runs already queued (`evodj`, `evospan`, `surleakypred`), which finish and are scored.
  - **No novelty claim:** every part of I13 exists in a 2026 JEPA paper. The combination, the ablation and the rotation measurement were not found in the searches made; that is "not found", pending a proper related-work pass.
- **2026-12-18** **S1: behaviour-cloning control, `aux_loss=bc`** (I13 build step 1). Run name `cube-sigreg-bc-s0`.
  - **What:** a head guesses the action chunk a_t from the note z_t alone (no next frame). Same head shape (3 linear layers, width 256, GELU), loss (mean squared error on the z-scored action) and weight (`bc.alpha` = `idm.alpha_inv` = 1) as IDM's encoder term, on the same frames z_0 .. z_{T-2}, so the only difference from IDM is whether z_{t+1} is seen. Gradient goes into the encoder.
  - **Why:** on expert data the action is close to a function of the current state, so an inverse model can score well by imitating the expert rather than linking two frames (ACRO, Lemma B.1). If `sigreg + bc` matches `sigreg + idm` on the rotation probe, IDM's gain is not about what changed between frames.
  - **Choice:** no counterpart of IDM's predictor term (BC never looks at a predicted note), so a bc run has no head gradient into the predictor. Noted, not tuned.
  - **Cost:** the head is as cheap as IDM's (both about 3 ms forward+backward on a laptop CPU at batch 128; a small share of a GPU step), so the step time matches the IDM arm.
  - Model and checkpoint format unchanged (the head lives with the loss terms, saved only in `resume.pt`).
- **2026-12-18** **Control: IDM on shuffled actions, `idm.shuffle_actions=true`** (master's request, before S2). Run name `cube-sigreg-idmshuf-s0`.
  - **What:** the same IDM head, both terms, same weights, gradient into the encoder as usual. The difference is the target: each clip's target is the action sequence of another clip in the batch, a cyclic shift by one. That is a fixed derangement (no clip keeps its own actions), and since the batch order is random, so is the pairing.
  - **Why:** it separates an "extra head" effect (more gradient, a second job for the notes) from action information. The targets have the real action distribution but say nothing about these frames. Strohm et al. ran this control (0.002 vs 0.348).
  - No random numbers are drawn, so the rest of the run (init, batch order) matches `sigreg + idm` exactly. Refused together with evo, whose judge is the IDM head.
  - **Cost:** none beyond the IDM arm (one tensor roll).
- **2026-12-18** **S2: persistence block, `streams.slow.enabled=true`** (I13 build step 2). Run names `cube-sigreg-none-slow-s0`, `cube-sigreg-idm-slow-s0`. Code: `regularizers/streams.py`.
  - **What:** a fixed block of the note gets one extra loss: change slowly within a clip. The default block is the last 24 of 192 dims (1/8, as in Slow SVReg, Ren … LeCun 2611.35007). SIGReg and the prediction loss still act on the whole note, so the model and checkpoint are unchanged.
  - **Loss:** for each block dim, E[(z_{t+1} − z_t)²] / (Var_batch(z) + eps), averaged over the block. The numerator uses consecutive real frames; the variance uses every frame in the batch. It reads 0 when the dim is constant within a clip and about 2 when frames are independent. Classical slow feature analysis (Wiskott & Sejnowski 2002) in a ratio form.
  - **Variance not detached:** with it in the graph the ratio is scale-invariant, so the block can't lower it by shrinking or inflating. With a detached variance, shrinking would pay. The only way down is to vary less within a clip than across clips. Tested: rescaling changes nothing, and the gradient along the block's own scale is zero.
  - **Weight 0.1, from gradient norms** on the encoder and projector (`scripts/stream_grad_norms.py`). The weight that makes the block pull as hard as the prediction loss is 0.058 at fresh weights and 0.169 at a trained Two-Room checkpoint (`tworoom-sigreg-idm-evo-s0`, 6 real batches of 32 clips). 0.1 is roughly their geometric middle. For reference, SIGReg pulls 0.43 against the prediction loss's 1.04 when trained. Measured on Two-Room because there is no Cube data on this machine; the script reruns on a Cube checkpoint in a minute on a GPU box. Not swept.
  - **Block ranges:** the config takes Python-style ranges ([-24, 0] = last 24). At load time they are rewritten as explicit [lo, hi], so the saved `config.yaml` names exact dims, with `enabled` per block, for the eval's per-block readers. Ranges outside the note, and overlapping enabled blocks, are refused.
  - **Logged:** `slow/slowness`, `slow/var` and the same for the rest of the note (`slow/rest_slowness`, `slow/rest_var`) on every row. `slow/eff_rank` and `slow/rest_eff_rank` on logged rows. On the trained Two-Room checkpoint, both block and rest read about 0.93–0.98, so the notes are far from slow at frameskip 5.
  - **Can't rule out (watch, don't fix):** the block may fill with the easiest slow thing (cube position) or with copies of one factor. SIGReg works against copies; the block's effective rank is logged.
  - **Cost:** 0.8 ms forward+backward per step on CPU at batch 128, plus 5 ms of rank logs on logged rows only. Negligible against a 0.35 s step.
  - Not in S2: the paper's gated residual predictor.
- **2026-12-18** **S3: progress block, `streams.prog.enabled=true`** (I13 build step 3). Run names `cube-sigreg-none-prog-s0`, `cube-sigreg-idm-prog-s0`, `cube-sigreg-idm-slow-prog-s0`. Code: `regularizers/streams.py` (`ProgTerm`), later frame in `data.py`, joint encoder pass in `train.py`.
  - **What:** a second fixed block of the note learns "how far along the episode am I": frames further apart in time should sit further apart in this block. Default block: the 24 dims before `slow`'s, [-48, -24] = [144, 168]. SIGReg and the prediction loss still act on the whole note; model and checkpoint unchanged.
  - **Hindsight frame:** each clip also reads one later frame from the same episode, u = 1..`max_ahead` (10) clip frames after its last frame, clipped at the episode end. u is drawn from a generator seeded by (`data_seed`, clip index), so it is the same in every worker and after a resume. Only `data.reader=frames` supports it; other readers are refused.
  - **Loss:** over the 5 frames (4 clip + later), every triple a < b < c in time adds relu(m + D(a,b) − D(a,c)) and relu(m + D(b,c) − D(a,c)): the far pair must be further apart than either near pair, by margin m = 0.1. D is the squared block distance divided by 2 × (total block variance over the batch's clip frames). That makes D about 1 for two unrelated frames and the loss scale-invariant, so the block can't satisfy it by inflating. The variance is not detached and uses the clip frames only, so the later frame gets gradient only through the triples it is in. A later frame clipped onto the clip's last frame (a tie) drops the triples it can't order: 10 triples per clip, 7 at a tie.
  - **Joint encoder pass (the key detail):** the later frame goes through the encoder in the same batch as the clip frames. The projector uses BatchNorm, which normalises each pass by its own batch statistics; a separate pass would shift every later frame by a constant offset, and the ranking could be won from that offset alone. A test checks the joint pass matches encoding all 5 frames as one clip; a separate-pass version fails it. The EMA target still sees only the clip.
  - **Logged:** `prog/rank_loss`, `prog/wrong_order` (share of triples ordered wrongly, 0.5 = chance) and the same for the rest of the note, `prog/far_dist`, `prog/later_dt`, `prog/triples`, `prog/var`; `prog/eff_rank` and `prog/rest_eff_rank` on logged rows.
  - **Weight 0.3, from gradient norms** (same method as S2): the weight matching the prediction loss's pull is 0.17 at fresh weights and 0.58 on the trained Two-Room checkpoint; 0.3 is about their geometric middle. Not swept. On that trained `sigreg + idm` checkpoint the block already orders 69% of triples right and the rest of the note 74% (chance 50%): time order is partly in the note before any S3 training.
  - **Can't rule out (watch, don't fix):** in Cube the easiest "progress" signal is the arm's pose along a reach, not the cube. If the block's readers track the arm and not the cube, that is the failure; the eval's per-block readers show it.
  - **Cost:** one extra frame through the encoder (5 instead of 4 per clip) plus one extra pixel read per clip in the loader. Timed on real Two-Room batches (CPU, batch 16, `sigreg + idm + slow` with and without prog): 38.4 s → 48.9 s per step, **+27%**, about the 5/4 extra encoder work. **Above the ~15% budget.** The first runs' `sec_per_step` against `cube-sigreg-idm-slow-s0` gives the real GPU number; if it is too high, a later frame for only a share of the clips cuts it proportionally.
  - **Prior work (no novelty claim):** temporal-distance / progress heads on JEPA notes exist: Time-to-Goal (2611.05847, on a frozen encoder; Cube 32 → 63), SD-JEPA (2605.31111, a subspace, parity with baseline), VF-JEPA (2601.00844, toy mazes, mixed results). Training it through the encoder into a fixed block was not found in I13's searches; "not found", pending the related-work pass.
