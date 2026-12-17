# CLAUDE.md

Standalone research repo: SUR (Slot-Usefulness Regularization) vs SIGReg in JEPA world models. Full brief: `docs/brief.md`. Decisions so far: bottom of `README.md`. Read both before working.

## How to work here
- Caleb is newer to ML. Explain the *why* behind every step in plain language, intuition before math.
- For a new direction, state the plan in a few lines; once Caleb says go, execute without re-asking. One idea per branch/PR.
- Caleb directs and does not review diffs. The master agent chat ("JEPA Research Brief") reviews every PR, runs the tests, resolves conflicts and merges to main in stack order. Other chats open PRs and send them to it; they never merge themselves.
- When unsure about an API, paper claim or link, check instead of guessing.
- Add every real decision to the decision log at the bottom of `README.md` (dated).

## Hard rules
- Thresholds `m` and `g_max` never receive gradients.
- No novelty claims until the Phase 0 related-work check is done.
- No big sweeps before Phase 1 says GO.
- Don't train or fine-tune large pretrained JEPAs (V-JEPA etc.).
- Baselines SUR must beat: `sigreg` AND `sigreg + idm` (inverse dynamics, Strohm et al. 2610.03137).
- Report mean ± 95% CI over ≥3 seeds. If probes improve but dream drift gets worse, SUR has not won.

## Practical
- Python 3.10 via `uv sync`. LeWM is a pinned submodule in `third_party/le-wm`; don't edit it, wrap it from `src/jepa_research/`.
- Training runs on AWS GPU instances (`--profile jepa`). Always shut instances down after a run.
- Never commit secrets (wandb key, AWS keys). Raw logs/checkpoints stay out of git.
