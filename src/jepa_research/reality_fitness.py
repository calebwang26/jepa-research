"""I22 reality fitness: which directions of the note does the model imagine correctly on the planner's
OWN plans?

I16 (precision.py) measures the imagination's error on recorded expert clips. The planner does not
propose expert actions: CEM searches for whatever makes the dream look good, and that is where the
dream is least checked. So here the model plans, the plan is run in the simulator, and the imagined
note is compared with the encoder's note of the frame the camera then saw.

    skill_d = 1 - sum (zhat_d - z_d)^2 / sum (z_d - z0_d)^2        (over the recorded plans)

1 = the dream got this direction's change exactly right; 0 = no better than "nothing changes";
below 0 = worse than that.

PlanRecorder records (run_planning(..., record=True)): for every committed plan the start note z0, the
goal note zg, and at 1..5 blocks the imagined note zhat and the real one z. Only notes of frames are
used in the fit. The simulator's success flag is saved beside each plan as a label (to show the
spectrum with and without plans made after the cube had already arrived); it is never an input to the
planner or to the skill.

Since format 2 a record also holds the committed actions (normalised as the model receives them, and
raw as sent to the environment) and simulator facts under names starting with `label_`. The facts are
labels for later analysis: load_record leaves them out unless asked, so spectrum and fit cannot use them.

Episodes are the unit of every split and resample: two plans of one episode are not independent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

HALVES_SEED = 0  # the one fixed split of the episodes that the hard rule uses
RECORD_FORMAT = 2  # 2: + actions, actions_raw and label_* arrays. A file without meta["format"] is 1
LABEL = "label_"
LABEL_FACTS = {"label_cube_pos": "privileged_block_0_pos", "label_cube_yaw": "privileged_block_0_yaw",
               "label_gripper_pos": "proprio_effector_pos", "label_gripper_opening": "proprio_gripper_opening",
               "label_gripper_contact": "proprio_gripper_contact"}  # record name -> the dataset's column
TOUCH = 0.5  # gripper contact (0..1) above this counts as touching, as in ReachTracker


# ----------------------------------------------------------------------------- recording


class PlanRecorder:
    """Records one batch of episodes. A pure observer: it wraps solver.solve and returns its output
    unchanged, and encodes copies of the frames the policy is shown.

    Needs envs that are not stopped at success (run_planning(record=True) builds the world with the
    environment's own terminate_at_goal=False), so every env commits budget / (horizon * block) plans
    and runs each to its end. In ordinary planning an env freezes when it succeeds, and the plans that
    worked would be missing from the record.

    start_facts: {dataset column: (n, ...)} simulator facts of the recorded rows the episodes start from;
    given, the record also gets the label_* arrays. They have to come from the dataset: at env step 0 the
    world's info dict still describes the random reset, because the dataset writes privileged_block_0_pos and
    the environment privileged/block_0_pos, so evaluate() does not overwrite them."""

    def __init__(self, model, n: int, horizon: int, block: int, budget: int, edits=(), start_facts=None):
        self.h, self.block, self.n = int(horizon), int(block), int(n)
        self.span = self.h * self.block
        if budget % self.span:
            raise ValueError(f"recording needs whole plans: budget {budget} is not a multiple of {self.span} env steps")
        self.model, self.edits, self.budget = model, list(edits), int(budget)
        self.plans = self.budget // self.span
        self.t, self.policy, self.solves = 0, None, 0
        self.notes = [None] * (self.budget // self.block + 1)  # real notes every `block` env steps
        self.zhat, self.zg = [None] * self.plans, [None] * self.plans
        self.success_step = np.full(self.n, -1)  # first env step after which the task counted as solved
        self.actions, self.raw = [None] * self.plans, [None] * self.budget
        self.start_facts = start_facts
        if start_facts is not None and (lost := [c for c in LABEL_FACTS.values() if c not in start_facts]):
            raise ValueError(f"start_facts lacks {', '.join(lost)}")
        self.facts = []  # per env step 0..budget: {label name: (n, d)}

    @torch.no_grad()
    def _encode(self, info: dict) -> torch.Tensor:
        """Notes of the current frames, preprocessed as the planner does (as PlanAudit._encode)."""
        info = {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in info.items()}
        for e in self.edits:
            info = e(info)
        prep = self.policy._prepare_info({k: info[k] for k in ("pixels", "fovea_xy") if k in info})
        dev = next(self.model.parameters()).device
        enc = {k: torch.as_tensor(v).to(dev).float() for k, v in prep.items()}
        return self.model.encode(enc)["emb"][:, -1].float().cpu()

    def _see(self, info: dict) -> None:
        """The state after self.t env steps."""
        if self.t:  # (at t = 0 the flag still describes the reset, before the recorded state was set)
            s = np.asarray(info["success"], bool).reshape(self.n, -1)[:, -1]
            self.success_step[(self.success_step < 0) & s] = self.t
        if np.asarray(info.get("terminated", False), bool).any():
            raise RuntimeError("an env stopped while recording: the world must be built with terminate_at_goal=False")
        if self.start_facts is not None:
            self.facts.append(self._facts(info))
        if self.t % self.block == 0:
            self.notes[self.t // self.block] = self._encode(info)

    def _facts(self, info: dict) -> dict:
        from .cube_planning import ReachTracker

        out = {}
        for name, col in LABEL_FACTS.items():
            if self.t == 0:
                v = self.start_facts[col]
            elif (k := ReachTracker._key(info, col)) is not None:
                v = ReachTracker._last(info, k)
            else:
                raise RuntimeError(f"the environment's info has no {col}: cannot save {name}")
            out[name] = np.array(v, np.float64).reshape(self.n, -1)
        return out

    def on_action(self, action) -> None:
        """What the policy hands the environment for this env step (a copy)."""
        self.raw[self.t - 1] = np.array(action).reshape(self.n, -1)

    def on_step(self, policy, info: dict) -> None:
        self.policy = policy
        self._see(info)
        self.t += 1

    def wrap_solver(self, solver):
        orig = solver.solve

        def solve(info_dict, init_action=None):
            out = orig(info_dict, init_action)
            self._dream(solver, info_dict, out)
            return out
        solver.solve = solve
        return solver

    @torch.no_grad()
    def _dream(self, solver, info_dict, out) -> None:
        """The notes the model imagines for the plan just committed, via the planner's own get_cost."""
        step = self.t - 1
        p, r = divmod(step, self.span)
        if r or len(next(iter(info_dict.values()))) != self.n:
            raise RuntimeError(f"unexpected replan at env step {step} for {len(next(iter(info_dict.values())))} of "
                               f"{self.n} envs: every env should replan together every {self.span} steps")
        dev, dt = solver.device, solver.dtype
        plan = out["actions"].to(dev, dt)
        hats, goals = [], []
        for i in range(self.n):  # one env at a time, as the solver scores them
            infos = {}
            for k, v in info_dict.items():
                v = v[i:i + 1]
                if torch.is_tensor(v):
                    infos[k] = v.to(dev, dt if v.is_floating_point() else None).unsqueeze(1)
                elif isinstance(v, np.ndarray):
                    infos[k] = v[:, None]
            self.model.get_cost(infos, plan[i:i + 1, None])
            hats.append(infos["predicted_emb"][0, 0, -self.h:].float().cpu())
            goals.append(infos["goal_emb"].reshape(-1, infos["goal_emb"].shape[-1])[-1].float().cpu())
        self.zhat[p], self.zg[p] = torch.stack(hats), torch.stack(goals)
        self.actions[p] = plan.float().cpu().numpy().copy()
        self.solves += 1

    def finish(self, final_info: dict) -> None:
        """After world.evaluate: the frame at the end of the last plan (no policy call sees it)."""
        if self.t != self.budget:
            raise RuntimeError(f"recorded {self.t} env steps, expected {self.budget}")
        self._see(final_info)
        if self.solves != self.plans:
            raise RuntimeError(f"recorded {self.solves} plans, expected {self.plans}")

    def result(self) -> dict:
        """One row per (env, plan): env (index in the batch), plan, z0, zg (N, D), zhat, z (N, H, D)
        at 1..H blocks, success_step (of the episode, -1 = never), and
          actions      (N, H, block * action_dim) normalised, as the model receives them
          actions_raw  (N, H, block, action_dim) as handed to the environment, if on_action was called
          label_*      simulator facts at the H + 1 block boundaries, the plan's start first: cube_pos and
                       gripper_pos (N, H + 1, 3) in metres, cube_yaw in radians, gripper_opening and
                       gripper_contact in 0..1 (N, H + 1)
          label_contact_in_block (N, H) touched after any env step of the block (its start not included)"""
        rows = [(i, p) for i in range(self.n) for p in range(self.plans)]
        real = torch.stack(self.notes, 1).numpy()  # (n, plans * H + 1, D)
        out = {"env": np.array([i for i, _ in rows]), "plan": np.array([p for _, p in rows]),
                "z0": np.stack([real[i, p * self.h] for i, p in rows]).astype(np.float32),
                "zg": np.stack([self.zg[p][i].numpy() for i, p in rows]).astype(np.float32),
                "zhat": np.stack([self.zhat[p][i].numpy() for i, p in rows]).astype(np.float32),
                "z": np.stack([real[i, p * self.h + 1:(p + 1) * self.h + 1] for i, p in rows]).astype(np.float32),
                "success_step": np.array([self.success_step[i] for i, _ in rows]),
                "actions": np.stack([self.actions[p][i] for i, p in rows])}
        if any(a is not None for a in self.raw):
            raw = np.stack(self.raw, 1).reshape(self.n, self.plans, self.h, self.block, -1)
            out["actions_raw"] = np.stack([raw[i, p] for i, p in rows])
        if self.facts:
            for name in LABEL_FACTS:
                v = np.stack([f[name] for f in self.facts], 1)  # (n, budget + 1, d)
                v = np.stack([v[i, p * self.span:(p + 1) * self.span + 1:self.block] for i, p in rows])
                out[name] = v[..., 0] if v.shape[-1] == 1 else v
            c = np.stack([f["label_gripper_contact"][:, 0] for f in self.facts], 1)[:, 1:] > TOUCH
            c = c.reshape(self.n, self.plans, self.h, self.block).any(-1)
            out["label_contact_in_block"] = np.stack([c[i, p] for i, p in rows])
        return out


def arrival_flags(success_step, plan, span: int = 25) -> dict:
    """arrived_before: the episode had already succeeded when this plan was made (ordinary planning never
    makes it). cut_short: it succeeded before this plan's last step (ordinary planning never finishes it,
    so never sees this pair); includes arrived_before."""
    s, t0 = np.asarray(success_step), np.asarray(plan) * span
    return {"arrived_before": (s > 0) & (s <= t0), "cut_short": (s > 0) & (s < t0 + span)}


def save_record(path, arrays: dict, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def load_record(path, labels: bool = False) -> tuple[dict, dict]:
    """(arrays, meta). The simulator facts (label_*) are left out unless labels=True: nothing that fits or
    plans may see them. Format-1 files have neither them nor the actions."""
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files if k != "meta" and (labels or not k.startswith(LABEL))}
        return arrays, json.loads(str(f["meta"]))


def dev_positions(h5, num_eval: int = 200, extra: int = 400, seed: int = 42) -> dict:
    """The practice rows: positions num_eval..num_eval+extra-1 of the planning list, minus every row
    whose EPISODE also holds one of the first num_eval (test) starts."""
    from .cube_planning import planning_starts

    rows, eps = planning_starts(h5, num_eval, seed, extra=extra)
    test = np.unique(eps[:num_eval])
    pos = np.arange(num_eval, num_eval + extra)
    shared = np.isin(eps[pos], test)
    return {"positions": pos[~shared], "dropped": pos[shared], "episodes": np.unique(eps[pos[~shared]]),
            "test_episodes": test, "rows": rows}


# ----------------------------------------------------------------------------- skill


def episode_sums(zhat, z, z0, episode, U=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(episodes, err, change): per episode and direction, the summed squared dream error and the summed
    squared real change. U (D, D): columns are the directions; None = raw note coordinates."""
    e, c = np.asarray(zhat, np.float64) - z, np.asarray(z, np.float64) - z0
    if U is not None:
        U = np.asarray(U, np.float64)
        e, c = e @ U, c @ U
    eps, inv = np.unique(np.asarray(episode), return_inverse=True)
    err, chg = np.zeros((len(eps), e.shape[1])), np.zeros((len(eps), e.shape[1]))
    np.add.at(err, inv, e ** 2)
    np.add.at(chg, inv, c ** 2)
    return eps, err, chg


def skill(err, change) -> np.ndarray:
    """1 - err / change per direction. A direction that never changes and is never wrong gets 0."""
    err, change = np.asarray(err, float), np.asarray(change, float)
    tiny = 1e-12 * max(float(change.max(initial=0.0)), 1e-300)
    return np.where((change <= tiny) & (err <= tiny), 0.0, 1.0 - err / np.maximum(change, tiny))


def halves(n_episodes: int, seed: int = HALVES_SEED) -> np.ndarray:
    """Bool mask: a random half of the episodes."""
    if n_episodes < 2:
        raise ValueError("a split-half check needs at least 2 episodes")
    m = np.zeros(n_episodes, bool)
    m[np.random.default_rng(seed).permutation(n_episodes)[: n_episodes // 2]] = True
    return m


def half_skills(err, chg, seed: int = HALVES_SEED) -> tuple[np.ndarray, np.ndarray]:
    a = halves(len(err), seed)
    return skill(err[a].sum(0), chg[a].sum(0)), skill(err[~a].sum(0), chg[~a].sum(0))


def cut_directions(err, chg, seed: int = HALVES_SEED) -> np.ndarray:
    """The hard rule: cut a direction only if its skill is <= 0 in BOTH halves of the episodes."""
    a, b = half_skills(err, chg, seed)
    return (a <= 0) & (b <= 0)


def rank_corr(a, b) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def worst_set(score, frac: float) -> set:
    """The frac of directions with the lowest score."""
    return set(np.argsort(score, kind="stable")[: max(1, int(round(frac * len(score))))].tolist())


def agreement(a, b) -> dict:
    """Do two skill spectra call the same directions worst? Overlap = shared part of the two worst sets
    (chance = the fraction itself), and the rank correlation over all directions."""
    out = {"rank_corr": rank_corr(a, b)}
    for q in (0.10, 0.25):
        x, y = worst_set(a, q), worst_set(b, q)
        out[f"worst{round(100 * q)}_overlap"] = len(x & y) / len(x)
    return out


def describe(err, chg, n_boot: int = 2000, n_splits: int = 200, seed: int = 0) -> dict:
    """The spectrum of one set of pairs: err, chg per episode (episode_sums)."""
    E, D = err.shape
    e, c = err.sum(0), chg.sum(0)
    s = skill(e, c)
    order = np.argsort(s, kind="stable")  # worst first
    by_err = np.sort(e)[::-1]
    rng = np.random.default_rng(seed)
    w = rng.multinomial(E, np.full(E, 1 / E), size=n_boot).astype(float)  # episodes drawn with replacement
    be, bc = w @ err, w @ chg
    boot = np.stack([skill(x, y) for x, y in zip(be, bc)])
    n_neg = (boot <= 0).sum(1)
    splits = []
    for k in range(n_splits):
        a, b = half_skills(err, chg, seed + k)
        splits.append((rank_corr(a, b), int(((a <= 0) & (b <= 0)).sum())))
    splits = np.array(splits)
    k = lambda f: max(1, int(round(f * D)))  # noqa: E731
    return {
        "episodes": int(E), "pooled_skill": float(1 - e.sum() / c.sum()),
        "n_skill_le0": int((s <= 0).sum()), "n_skill_le0_ci95": [float(x) for x in np.percentile(n_neg, [2.5, 97.5])],
        "n_surely_le0": int((np.percentile(boot, 97.5, axis=0) <= 0).sum()),
        "n_cut_both_halves": int(cut_directions(err, chg).sum()),
        "n_cut_both_halves_over_splits": [float(x) for x in np.percentile(splits[:, 1], [5, 50, 95])],
        # concentration: 10 / 25 / 50% would mean the error is spread evenly
        "error_share_largest": {str(p): float(by_err[:k(p / 100)].sum() / e.sum()) for p in (10, 25, 50)},
        "error_share_lowest_skill": {str(p): float(e[order[:k(p / 100)]].sum() / e.sum()) for p in (10, 25, 50)},
        "split_half_rank_corr": {"median": float(np.median(splits[:, 0])),
                                 "p5_p95": [float(x) for x in np.percentile(splits[:, 0], [5, 95])],
                                 "fixed_split": float(splits[0, 0]) if seed == HALVES_SEED else None},
        "skill_quantiles": {str(q): float(np.percentile(s, q)) for q in (0, 10, 25, 50, 75, 90, 100)},
        "order_worst_first": [int(i) for i in order], "skill_sorted": [float(x) for x in s[order]],
        "skill": [float(x) for x in s], "err": [float(x) for x in e], "change": [float(x) for x in c],
    }


def spectrum(rec: dict, bases: dict, expert: dict | None = None, n_boot: int = 2000, n_splits: int = 200,
             span: int = 25) -> dict:
    """rec: load_record's arrays. bases: {name: U or None}. expert: {name: {"err": (D,), "change": (D,) or
    None}} at the planner's horizon, in the same basis (I16's fit). See describe() for the numbers."""
    H = rec["z"].shape[1]
    flags = arrival_flags(rec["success_step"], rec["plan"], span)
    ok = rec["success_step"] > 0
    every = np.ones(len(ok), bool)
    subsets = {"all": every, "not_arrived": ~flags["arrived_before"], "as_in_ordinary_planning": ~flags["cut_short"],
               "episodes_solved": ok, "episodes_failed": ~ok, "plan0": rec["plan"] == 0, "plan1": rec["plan"] == 1}
    out = {"horizon_blocks": int(H), "pairs": {k: int(m.sum()) for k, m in subsets.items()}, "bases": {}}
    for name, U in bases.items():
        def sums(mask, k=H):
            return episode_sums(rec["zhat"][mask, k - 1], rec["z"][mask, k - 1], rec["z0"][mask],
                                rec["episode"][mask], U)[1:]

        b = {"subsets": {}, "agreement_with_all": {}, "by_horizon": {}}
        for sub, mask in subsets.items():
            if len(np.unique(rec["episode"][mask])) < 4:
                continue
            full = sub in ("all", "not_arrived", "as_in_ordinary_planning")
            b["subsets"][sub] = describe(*sums(mask), n_boot=n_boot if full else 200, n_splits=n_splits if full else 20)
        head = np.array(b["subsets"]["all"]["skill"])
        for sub, d in b["subsets"].items():
            if sub != "all":
                b["agreement_with_all"][sub] = agreement(head, np.array(d["skill"]))
        for k in range(1, H + 1):
            e, c = (x.sum(0) for x in sums(every, k))
            s = skill(e, c)
            b["by_horizon"][f"k{k}"] = {"pooled_skill": float(1 - e.sum() / c.sum()), "n_skill_le0": int((s <= 0).sum()),
                                        "median_skill": float(np.median(s))}
        x = (expert or {}).get(name)
        if x is not None:
            err, chg = np.array(b["subsets"]["all"]["err"]), x.get("change")
            b["expert_clips"] = {"spearman_skill_vs_expert_err": rank_corr(head, x["err"]),
                                 "spearman_err_vs_expert_err": rank_corr(err, x["err"])}
            if chg is not None:
                xs = skill(x["err"], chg)
                b["expert_clips"].update(agreement(head, xs), n_skill_le0=int((xs <= 0).sum()),
                                         pooled_skill=float(1 - np.sum(x["err"]) / np.sum(chg)),
                                         skill=[float(v) for v in xs])
        out["bases"][name] = b
    return out


def spectrum_table(r: dict) -> str:
    """The short printed version."""
    L = [f"pairs at {r['horizon_blocks']} blocks: " + ", ".join(f"{k} {v}" for k, v in r["pairs"].items())]
    for name, b in r["bases"].items():
        D = len(b["subsets"]["all"]["skill"])
        L += ["", f"basis {name} ({D} directions)",
              f"  {'pairs':<26}{'pooled':>8}{'skill<=0':>10}{'95% CI':>12}{'cut':>5}{'err in largest 10/25/50%':>27}"
              f"{'split-half r':>14}{'worst10/25 shared':>19}{'rank r':>8}"]
        for sub, d in b["subsets"].items():
            lo, hi = d["n_skill_le0_ci95"]
            sh = d["error_share_largest"]
            a = b["agreement_with_all"].get(sub)
            L.append(f"  {sub:<26}{d['pooled_skill']:>8.2f}{d['n_skill_le0']:>10}{f'{lo:.0f}-{hi:.0f}':>12}"
                     f"{d['n_cut_both_halves']:>5}{' / '.join(f'{100 * sh[p]:.0f}%' for p in ('10', '25', '50')):>27}"
                     f"{d['split_half_rank_corr']['median']:>14.2f}"
                     + (f"{a['worst10_overlap']:>12.0%} /{a['worst25_overlap']:>4.0%}{a['rank_corr']:>9.2f}" if a else ""))
        q = b["subsets"]["all"]["skill_quantiles"]
        L.append("  skill, worst to best (0/10/25/50/75/90/100%): " + "  ".join(f"{v:.2f}" for v in q.values()))
        L.append("  by horizon (blocks): " + "  ".join(
            f"{k} pooled {v['pooled_skill']:.2f}, {v['n_skill_le0']} <=0" for k, v in b["by_horizon"].items()))
        x = b.get("expert_clips")
        if x:
            L.append(f"  against I16's expert clips: rank r of skill with expert error {x['spearman_skill_vs_expert_err']:.2f}"
                     f", of error with expert error {x['spearman_err_vs_expert_err']:.2f}"
                     + (f", of skill with expert skill {x['rank_corr']:.2f} (worst 10/25% shared {x['worst10_overlap']:.0%}/"
                        f"{x['worst25_overlap']:.0%}; expert skill<=0: {x['n_skill_le0']})" if "n_skill_le0" in x else ""))
        L.append(f"  HARD RULE (skill <= 0 in both episode halves) cuts {b['subsets']['all']['n_cut_both_halves']} of {D}")
    return "\n".join(L)


# ----------------------------------------------------------------------------- selection: cost weights per condition

CONDITIONS = ("uniform", "hard", "soft", "random", "anti", "expert", "expert_n")
MIN_CUT = 5  # fewer cut directions than this, or more than half, and re-planning asks for an explicit override


def mask_weights(cut) -> np.ndarray:
    """0 on the cut directions, equal on the rest, mean 1."""
    cut = np.asarray(cut, bool)
    if cut.all():
        raise ValueError("every direction is cut: nothing left to plan with")
    return (~cut * (len(cut) / (~cut).sum())).astype(np.float32)


def top_n(score, n: int) -> np.ndarray:
    m = np.zeros(len(score), bool)
    m[np.argsort(-np.asarray(score), kind="stable")[:n]] = True
    return m


def random_cut(D: int, n: int, seed: int = 0) -> np.ndarray:
    """n random directions. The same seed with a larger n only adds directions (generation 2 nests)."""
    m = np.zeros(D, bool)
    m[np.random.default_rng([22, seed]).permutation(D)[:n]] = True
    return m


def odd_cut(cut) -> str | None:
    """Why this count should not be re-planned without a look at it, or None."""
    n, D = int(np.sum(cut)), len(cut)
    if n < MIN_CUT:
        return f"the hard rule cuts only {n} of {D} directions (fewer than {MIN_CUT}): hard, random and anti are all nearly uniform"
    if n > D / 2:
        return f"the hard rule cuts {n} of {D} directions (more than half)"
    return None


def condition_weights(fit: dict, name: str, seed: int = 0) -> np.ndarray | None:
    """Goal-cost weights per direction, mean 1. None = the planner's own unmodified cost (uniform).
      hard      cut what fails in both halves of the practice episodes
      soft      I16's precision weights (1 / error, kept in [0.25, 4]) from the planner's plans
      random    as many directions as hard, at random      anti      as many, the most skilful ones
      expert    cut what has skill <= 0 on I16's expert clips (its own count)
      expert_n  as many as hard, the least skilful on expert clips"""
    cut, D = fit["cut"], len(fit["cut"])
    if name == "uniform":
        return None
    if name == "hard":
        return mask_weights(cut)
    if name == "soft":
        from .precision import EPS, normalised_weights

        return normalised_weights(torch.from_numpy(np.asarray(fit["err_mean"], np.float32)) + EPS).numpy()
    if name == "random":
        return mask_weights(random_cut(D, int(cut.sum()), seed))
    if name == "anti":
        return mask_weights(top_n(fit["skill"], int(cut.sum())))
    if name in ("expert", "expert_n"):
        if fit.get("expert_skill") is None:
            raise ValueError(f"condition {name} needs I16's expert fit: rerun fit with --expert / --expert-pca")
        x = fit["expert_skill"]
        return mask_weights(x <= 0 if name == "expert" else top_n(-x, int(cut.sum())))
    raise ValueError(f"unknown condition {name!r}: {', '.join(CONDITIONS)}")


def fit_selection(rec: dict, U=None, expert: dict | None = None, previous_cut=None) -> dict:
    """What the re-planning needs, from the practice record at the planner's horizon. previous_cut: the
    directions an earlier generation cut; they stay cut."""
    _, err, chg = episode_sums(rec["zhat"][:, -1], rec["z"][:, -1], rec["z0"], rec["episode"], U)
    new = cut_directions(err, chg)
    cut = new if previous_cut is None else new | np.asarray(previous_cut, bool)
    x = expert if expert is not None and expert.get("change") is not None else None
    return {"U": U, "cut": cut, "failing_now": new, "skill": skill(err.sum(0), chg.sum(0)),
            "err_mean": err.sum(0) / len(rec["z0"]), "expert_skill": None if x is None else skill(x["err"], x["change"])}


def save_fit(path, fit: dict, meta: dict) -> None:
    save_record(path, {k: v for k, v in fit.items() if v is not None}, meta)


def load_fit(path) -> tuple[dict, dict]:
    arrays, meta = load_record(path)
    return {"U": None, "expert_skill": None, **arrays}, meta


def sign_test(a, b, mask=None) -> dict:
    """Paired: episodes a solved and b did not (won), the reverse (lost), exact two-sided sign test."""
    from scipy.stats import binomtest

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    m = np.ones(len(a), bool) if mask is None else np.asarray(mask, bool)
    won, lost = int((a & ~b & m).sum()), int((b & ~a & m).sum())
    return {"won": won, "lost": lost, "p": float(binomtest(won, won + lost).pvalue) if won + lost else 1.0}
