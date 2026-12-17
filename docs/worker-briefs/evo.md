# Worker brief: grounded SUR, the "evolution version"

You are a **worker chat**. The master agent is the Claude Code session named **jepa-research-64** (the "JEPA Research Brief" chat). It sets direction with Caleb, reviews every PR and merges.
- You never merge.
- You never launch AWS or cloud resources. This job is CPU-only.
- Report to the master with `SendMessage` (to `jepa-research-64`): when you start, when you hit a design question that changes the plan, and when your PR is ready.
- Caleb may also talk to you directly; his word overrides this brief.

## Read first
- `CLAUDE.md`, `docs/brief.md` (esp. Section 5), the README decision log (bottom), `docs/related-work.md` §E.
- `src/jepa_research/regularizers/{base,sur,aux,anti_collapse}.py`, `src/jepa_research/train.py`, `configs/base.yaml`.
- `tests/test_sur.py`, `tests/test_resume.py`, `tests/conftest.py`.
- LeWM model code: `third_party/le-wm/jepa.py`, `module.py`. Don't edit the submodule; wrap it from `src/`.

## Setup
- Make your own git worktree; other chats work in this repo at the same time. Branch `p4/evo` off `origin/main`, then `git submodule update --init`.
- Python: `uv sync`, or the venv at `/Users/calebwang/GitHub/JEPA research/.venv/bin/python` with `PYTHONPATH=src`.
- The full suite must stay green: `python -m pytest -q tests/` (68 pass today).
- **Never use a bare `git stash`.** The stash is shared across worktrees.

## Why this exists
SUR (`sur.py`, merged) gives each latent slot a minimum effect on the predicted future:
- a JVP nudge per slot;
- a floor `m`;
- a growth ceiling `g_max = 1.19`, measured in MuJoCo;
- signed-constraint Lagrange weights λ.

Caleb spotted its weakness: "usefulness" is judged against the model's **own** next notes, which is self-referential. So SUR can't pull in missing information (e.g. cube rotation). It also only forces slots to be *used*; it never evicts any.

The evolution version adds the three ingredients of selection:
1. **Grounded fitness:** judged against something real.
2. **Selection:** unfit slots die.
3. **Variation:** dead slots are re-initialized and get a fresh chance.

Related work (§E) found nothing doing per-slot grounded fitness plus reset in JEPA world models. ReDo (arXiv 2302.12902) recycles dormant neurons, but only in model-free RL. **Our contribution must be the per-slot mechanism.**

## What to build (one PR, one idea)
1. **Grounded per-slot fitness** f_i: the effect of a σ_i nudge of slot i on a grounded output, made unitless like SUR's r_i.
   - Primary grounding: the IDM head (`aux.py`). It predicts the **real recorded action** from (z_t, z_{t+1}). For example, f_i = ‖∂â/∂z_i‖·σ_i / std(a), or relative to the head's own error; your call, justify it.
   - Nudge slot i in z_t and/or z_{t+1}; document which.
   - Reuse SUR's batched-JVP pattern: eval mode, fp32, the sdpa MATH kernel where attention is involved.
   - It requires `aux_loss=idm`; fail clearly otherwise.
   - Design cleanly how the term reaches the IDM head (build order, or a small interface addition), with no hacks.
   - Optional, only if time allows and it stays clean: a hindsight-value fitness. Clips are only 4 frames, so steps-to-go labels are tiny. If it's not worth it, write a short design note instead.
2. **Selection.** Keep a per-slot running average of fitness (buffers, no gradients), updated only for the slots sampled each step.
   - A slot is unfit if its running fitness stays below a threshold for a patience window.
   - The threshold is **measured, never learned** (hard rule). For example, relative to the head's noise level; justify the choice.
3. **Variation (reset), ReDo-style.** For an unfit slot i:
   - re-initialize the weights that **write** z_i: the row of the projector's final Linear that outputs z_i (check `module.MLP`; mind BatchNorm);
   - zero the weights that **read** z_i: predictor input columns, IDM head input columns, anything else that reads z;
   - reset the AdamW state for exactly those entries.

   That needs optimizer access in a hook. Add a minimal, clean extension to the LossTerm/Trainer interface, and keep every existing term working. Cap resets (k slots per interval) and add a cooldown so a reborn slot has time to learn. Log every reset.
4. Keep SUR's floor and growth ceiling available alongside it (config flags). The arm "sigreg + idm + evo" = SUR floor/ceiling + grounded fitness + reset.
5. **Config.** Put it in an `evo:` block (or under `sur:`) in `configs/base.yaml`, **off by default**, so existing runs are unchanged. The run name must mark evo runs, the way `-sur` does today.
6. **Resume.** All new state (fitness averages, patience counters, cooldowns, generators) must survive the existing mid-epoch resume: resumed must be bit-identical to uninterrupted, following the pattern in `tests/test_resume.py`.

## Tests (`tests/test_evo.py`): CPU, fast
- Fitness matches the closed form on a linear toy IDM head. On the real tiny LeWM, the JVP matches a finite difference.
- A planted slot the IDM head can't use gets low fitness; a slot that carries the action gets high fitness.
- A reset fires for a persistently unfit slot, and only for it:
  - healthy slots' weights are untouched;
  - optimizer state is zeroed for exactly those entries;
  - the cap and cooldown are respected.
- Thresholds and running averages are buffers, never parameters.
- Off by default. A trainer smoke run with evo on runs and logs. Resume is bit-identical with evo on.
- The full suite is green.

## Deliverables
- Code and tests, plus a dated decision-log entry at the bottom of `README.md`. Explain choices in plain language: Caleb is newer to ML, so intuition first.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Push `p4/evo` and open a PR against main. The PR body ends with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
- Send the master (`jepa-research-64`):
  - the PR number;
  - every design choice this brief leaves open, and why;
  - test results;
  - risks: resets disturbing SIGReg statistics, BatchNorm interaction;
  - extra compute per step vs. SUR;
  - anything that needs a decision.

If something in this brief is wrong or impossible given the code, say so instead of forcing it.
