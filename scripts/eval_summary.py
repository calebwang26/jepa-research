"""One Markdown table from many eval_run.py results: per arm, mean +/- 95% CI over seeds.

    python scripts/eval_summary.py results/phase3/eval/ > results/phase3/eval/summary.md

CI: t-distribution, mean +/- t(0.975, n-1) * sd / sqrt(n), sd with n-1. With one seed
there is no CI ("n=1"). CLAUDE.md rule, checked against each baseline arm
(*-sigreg-none, *-sigreg-idm): if the rotation probes improve but dream drift at
k=10 gets worse, the arm is marked "not a win". The rule is checked twice, with
normalized drift and with the imagination's drift in cube position (pos_self_cm, cm),
and disagreements are flagged.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:  # jepa_research (snap-back verdicts)
    sys.path.insert(0, str(_SRC))

# The rows of the table, in order (any other metric found is listed after them).
HEADLINE = [
    "plan/all/success", "plan/must_move/success", "plan/turn_needed/success",
    "plan/all/success_pose15", "plan/must_move/success_pose15", "plan/turn_needed/success_pose10",
    "plan/turn_needed/success_pose15", "plan/turn_needed/success_pose30",
    "plan/turn_needed/yaw_err_end_median", "plan/turn_needed/yaw_err_start_median",
    "plan/turn_needed/yaw_err_end_mean", "plan/turn_needed/yaw_err_start_mean", "plan/turn_needed/yaw_err_halved",
    # same checkpoint, the run's distractor painted on the planner's frames (runs trained with one)
    "plan/distractor/all/success", "plan/distractor/must_move/success", "plan/distractor/turn_needed/success",
    "plan/distractor/all/success_pose15", "plan/distractor/must_move/success_pose15",
    "plan/distractor/turn_needed/success_pose15", "plan/distractor/turn_needed/yaw_err_end_median",
    # I16: same checkpoint, goal cost weighted by the imagination's per-dimension precision
    "plan/precision/all/success", "plan/precision/must_move/success", "plan/precision/turn_needed/success",
    "plan/precision/all/success_pose15", "plan/precision/must_move/success_pose15",
    "plan/precision/turn_needed/success_pose15", "plan/precision/turn_needed/yaw_err_end_median",
    "plan/audit/expert_rank", "plan/audit/cost_expert_over_onestep",
    "plan/audit/gap_k1_over_onestep_success", "plan/audit/gap_k1_over_onestep_failure",
    "plan/audit/gap_k5_over_onestep_failure",
    "probe/rotation_mean/linear", "probe/rotation_mean/knn", "probe/rotation_mean/trees",
    "probe/cube_pos_mean/linear", "probe/cube_pos_mean/trees", "probe/cube_yaw_mean/linear", "probe/cube_yaw_mean/trees",
    "probe/distractor_xy_mean/linear", "probe/distractor_xy_mean/knn", "probe/distractor_xy_mean/trees",
    "probe/distractor_rgb_mean/linear", "probe/distractor_rgb_mean/knn", "probe/distractor_rgb_mean/trees",
    "drift/k1/model", "drift/k5/model", "drift/k10/model",
    "drift/k1/copy_last", "drift/k5/copy_last", "drift/k10/copy_last",
    "pdrift/k1/pos_cm/model", "pdrift/k5/pos_cm/model", "pdrift/k10/pos_cm/model",
    "pdrift/k10/pos_cm/copy_last", "pdrift/k10/pos_cm/reader",
    "pdrift/k1/pos_self_cm/model", "pdrift/k5/pos_self_cm/model", "pdrift/k10/pos_self_cm/model",
    "pdrift/k10/pos_self_cm/copy_last",
    "pdrift/k10/yaw_self_deg/model", "pdrift/k10/yaw_self_deg/copy_last",
    # the dream along the EXECUTED plan (drift above follows the expert's actions): the model's predicted
    # final cost of the plan an episode ends on vs the real final frame's cost (PlanAudit end of episode)
    "plan/audit/end_q50/pred_median_failure", "plan/audit/end_q50/real_median_failure",
    "plan/audit/end_q50/real_median_success",
    "plan/audit/end_q75/failures", "plan/audit/end_q75/dream_wrong", "plan/audit/end_q75/aliasing",
    "plan/audit/end_q75_turn_needed/dream_wrong", "plan/audit/end_q75_turn_needed/aliasing",
    "health/effective_rank", "health/dead_slots",
    "health/redundancy/slots_r2_gt_0.9", "health/redundancy/slots_r2_gt_0.99", "health/redundancy/pairs_corr_gt_0.9",
    "health/redundancy/pcs_90", "health/redundancy/pcs_99",
    "health/redundancy/loo_pos_droppable", "health/redundancy/loo_yaw_droppable", "health/redundancy/loo_both_droppable",
]
PROBE_KEY, DRIFT_KEY, POS_DRIFT_KEY = "probe/rotation_mean/linear", "drift/k10/model", "pdrift/k10/pos_self_cm/model"
BASELINE_SUFFIXES = ("-sigreg-none", "-sigreg-idm")
SUBSETS = ("all", "must_move", "turn_needed")
OLD_SEED = " †"
OLD_SEED_NOTE = ("† = planned before per-episode planner seeds (2026-12-18). The same model rescored with them can change "
                 "on many more episodes than a change of graphics card causes, so don't compare a † number with one "
                 "without †; rescore the run first.")


def old_seeding(run: dict) -> bool:
    """Was this run planned before per-episode planner seeds? (eval_run records plan_seeding since then)"""
    return "plan/all/success" in run["metrics"] and (run.get("plan_seeding") or {}).get("seeding") != "episode"


def is_pct(key: str) -> bool:
    return key.startswith("plan/") and ("/success" in key or key.endswith("/yaw_err_halved"))


def wilson(p: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson interval for a proportion p observed on n episodes."""
    if n <= 0:
        return float("nan"), float("nan")
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def planning_per_run(arms: dict) -> list[str]:
    """One row per run: the planning numbers over its own episodes, with a 95% Wilson
    interval and n, so a single-seed difference can be judged against episode noise."""
    runs = sorted((r for a in arms for r in arms[a]), key=lambda r: r["name"])
    runs = [r for r in runs if "plan/all/success" in r["metrics"]]
    if not runs:
        return []

    def prop(m, key, n):
        p = m.get(key)
        if p is None or n is None:
            return "–"
        lo, hi = wilson(p, int(n))
        return f"{100 * p:.0f} [{100 * lo:.0f}–{100 * hi:.0f}]"

    def deg(m, key):
        return f"{m[key]:.1f}" if key in m else "–"

    out = ["", "## Planning per run (95% Wilson CI over episodes)", "",
           "Every run on the same 200 start rows. Runs rescored on 600 rows show those 200 here (identical rows, "
           "per-episode seeding) and the 600-row success in the last column; the 600 rows are only compared "
           "between runs that all have them.", "",
           "Success = cube within 4 cm of the goal (LeWM/OGBench's rule; it ignores the cube's rotation). "
           "pose<d> = that AND the cube's final yaw within d degrees of the goal's (folded to the cube's 90-degree "
           "symmetry, so errors run 0-45 and a random yaw averages 22.5). Yaw error on turn_needed: median at the "
           "end vs at the start (= what doing nothing leaves); halved = share of turn_needed episodes whose yaw "
           "error ended below half its starting value.", "",
           "| run | " + " | ".join(f"{s} (n)" for s in SUBSETS)
           + " | turn pose10 | turn pose15 | turn pose30 | turn yaw err end / start (median °) | turn halved"
           + " | 600 rows: " + " / ".join(SUBSETS) + " |",
           "|---|" + "---|" * (len(SUBSETS) + 6)]
    for r in runs:
        for p, label in (("plan/", r["name"]), ("plan/distractor/", f"{r['name']} + distractor"),
                         ("plan/precision/", f"{r['name']} + precision")):
            m = r["metrics"]
            if f"{p}all/success" not in m:
                continue
            label += OLD_SEED if old_seeding(r) else ""
            n = {s: m.get(f"{p}{s}/n") for s in SUBSETS}
            tn = n["turn_needed"]
            out.append(f"| {label} | " + " | ".join(f"{prop(m, f'{p}{s}/success', n[s])} ({n[s]})" for s in SUBSETS)
                       + " | " + " | ".join(prop(m, f"{p}turn_needed/success_pose{d}", tn) for d in (10, 15, 30))
                       + f" | {deg(m, p + 'turn_needed/yaw_err_end_median')} / {deg(m, p + 'turn_needed/yaw_err_start_median')}"
                       + f" | {prop(m, p + 'turn_needed/yaw_err_halved', tn)}"
                       + " | " + (" / ".join(f"{100 * m[f'plan/rows600/{s}/success']:.1f}" for s in SUBSETS)
                                  if p == "plan/" and "plan/rows600/all/success" in m else "–") + " |")
    if any(old_seeding(r) for r in runs):
        out += ["", OLD_SEED_NOTE]
    return out


def t975(df: int) -> float:
    try:
        from scipy.stats import t

        return float(t.ppf(0.975, df))
    except ImportError:  # pragma: no cover
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
        return table.get(df, 1.96)


def mean_ci(values) -> tuple[float, float | None, int]:
    """(mean, half-width of the 95% CI or None if n < 2, n), ignoring NaN."""
    v = [float(x) for x in values if x is not None and not math.isnan(float(x))]
    n = len(v)
    if n == 0:
        return float("nan"), None, 0
    mu = sum(v) / n
    if n < 2:
        return mu, None, n
    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (n - 1))
    return mu, t975(n - 1) * sd / math.sqrt(n), n


# probe means over target groups, added at load time: R^2 averaged over the group's targets, per reader
PROBE_GROUPS = {
    "cube_pos_mean": ("cube_pos_x", "cube_pos_y", "cube_pos_z"),
    "cube_yaw_mean": ("cube_yaw_cos4x", "cube_yaw_sin4x"),
    "distractor_xy_mean": ("distractor_x", "distractor_y"),       # I13 phase 2: lower = the note dropped it
    "distractor_rgb_mean": ("distractor_r", "distractor_g", "distractor_b"),
}


def label(key: str) -> str:
    return key + " (lower is better)" if "/distractor_" in key else key


def add_probe_means(m: dict) -> dict:
    for group, targets in PROBE_GROUPS.items():
        for reader in ("linear", "knn", "trees"):
            vals = [m[f"probe/{t}/{reader}"] for t in targets if f"probe/{t}/{reader}" in m]
            if len(vals) == len(targets):
                m.setdefault(f"probe/{group}/{reader}", float(sum(vals) / len(vals)))
    return m


def load(folder: Path) -> dict[str, list[dict]]:
    arms = defaultdict(list)
    for p in sorted(Path(folder).glob("*/metrics.json")):
        r = json.loads(p.read_text())
        r["_dir"] = str(p.parent)
        add_probe_means(r["metrics"])
        comparable_planning(r["metrics"])
        arms[r["arm"]].append(r)
    return arms


def comparable_planning(m: dict) -> None:
    """Runs rescored on 600 start rows (eval_run --plan-extra) keep today's 200 as plan/first200/*. Every
    table compares arms on the SAME 200 rows, so plan/<subset>/* takes the first-200 value and the 600-row
    value moves to plan/rows600/<subset>/* (shown beside it in the per-run table, never pooled with 200-row
    runs). In place; runs without plan/first200 are unchanged."""
    first = {k[len("plan/first200/"):]: v for k, v in m.items() if k.startswith("plan/first200/")}
    if not first:
        return
    for rest, v in first.items():
        if f"plan/{rest}" in m:
            m[f"plan/rows600/{rest}"] = m[f"plan/{rest}"]
        m[f"plan/{rest}"] = v


def fmt(mu, h, n, pct=False) -> str:
    if n == 0:
        return ""
    s = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}" if abs(x) < 100 else f"{x:.0f}")
    return f"{s(mu)} ± {s(h)}" if h is not None else f"{s(mu)} (n=1)"


def verdicts(stats: dict) -> list[str]:
    """'not a win' if the probe metric is higher but drift is also higher than a baseline."""
    lines = []
    baselines = [a for a in stats if a.endswith(BASELINE_SUFFIXES)]
    for arm in stats:
        if arm in baselines:
            continue
        for b in baselines:
            p, bp = stats[arm].get(PROBE_KEY), stats[b].get(PROBE_KEY)
            d, bd = stats[arm].get(DRIFT_KEY), stats[b].get(DRIFT_KEY)
            if not (p and bp and d and bd) or any(math.isnan(x[0]) for x in (p, bp, d, bd)):
                lines.append(f"- {arm} vs {b}: not enough data")
                continue
            dp, dd = p[0] - bp[0], d[0] - bd[0]
            tag = "**not a win** (probes up, drift worse)" if dp > 0 and dd > 0 else "ok by the drift rule"
            line = f"- {arm} vs {b}: rotation probe {dp:+.3f}, drift k=10 {dd:+.3f}: {tag}"
            q, bq = stats[arm].get(POS_DRIFT_KEY), stats[b].get(POS_DRIFT_KEY)
            if q and bq and not math.isnan(q[0]) and not math.isnan(bq[0]):
                dq = q[0] - bq[0]
                tag2 = "**not a win** (probes up, drift worse)" if dp > 0 and dq > 0 else "ok by the drift rule"
                line += f"; imagination drift in cube position k=10 {dq:+.2f} cm: {tag2}"
                if tag2 != tag:
                    line += " (**the two drift measures disagree**)"
            lines.append(line)
    return lines


DERIVED_LABELS = {"sleep": "idm + sleep", "nap": "idm + nap",
                  "cons": "slow average (all)", "conspred": "slow average (predictor)"}
# derived kinds whose ENCODER differs from the source (I19 consolidate, what=all): readers are expected to
# move, so they are shown as rows instead of checked for equality
ENCODER_CHANGED = ("cons",)
DERIVED_READERS = ["probe/rotation_mean/linear", "probe/cube_pos_mean/linear", "probe/cube_yaw_mean/linear",
                   "health/effective_rank"]


def derived_label(kind: str) -> str:
    """sleep -> 'idm + sleep'; snapknn30 -> 'snap-back knn α=0.30'; snapknn30k1cose2 -> '... α=0.30, k=1,
    cosine, every 2 steps'."""
    import re
    m = re.match(r"^snap([a-z]+?)(\d+)(?:k(\d+))?(cos)?(?:e(\d+))?$", kind)
    if m:
        more = (f", k={m.group(3)}" if m.group(3) else "") + (", cosine" if m.group(4) else "") \
            + (f", every {m.group(5)} steps" if m.group(5) else "")
        return f"snap-back {m.group(1)} α={int(m.group(2)) / 100:.2f}{more}"
    return DERIVED_LABELS.get(kind, kind)


DERIVED_PLAN = [
    "plan/all/success", "plan/must_move/success", "plan/turn_needed/success",
    "plan/all/success_pose15", "plan/must_move/success_pose15", "plan/turn_needed/success_pose10",
    "plan/turn_needed/success_pose15", "plan/turn_needed/success_pose30",
    "plan/turn_needed/yaw_err_end_median", "plan/turn_needed/yaw_err_end_mean", "plan/turn_needed/yaw_err_halved",
]
# what only the encoder decides: with the encoder frozen these must equal the source run's
FROZEN_PREFIXES = ("probe/", "probe_block/", "health/")


def derived_runs(arms: dict) -> list[str]:
    """Runs made from one finished run (name <source>-<kind>, e.g. cube-sigreg-idm-s2-sleep: the source's
    encoder frozen, only the predictor retrained; or cube-sigreg-idm-s2-snapknn30: the source's checkpoint
    unchanged, with I14 snap-back cleaning up every imagined note). Each is shown next to its source run,
    not pooled as a seed:
    drift at every horizon and the pose-aware planning rows. Readers on the notes should be identical to the
    source's (same frozen encoder, same episodes); that is checked here, not reported as a result."""
    import re
    runs = {r["name"]: r for a in arms for r in arms[a]}
    groups = defaultdict(list)
    for name in sorted(runs):
        m = re.match(r"^(.*-s(\d+))-([a-z][a-z0-9]*)$", name)
        if m and m.group(1) in runs:
            groups[m.group(1)].append((name, m.group(3), m.group(2)))
    out = []
    for src, kids in groups.items():
        seed = kids[0][2]
        cols = [(src, f"{src} (source)")] + [(n, f"{derived_label(kind)} (seed {seed})") for n, kind, _ in kids]
        snaps = any(kind.startswith("snap") for _, kind, _ in kids)
        how = "sleep, nap: same encoder, predictor retrained; cons: slow weight average" + (
            "; snap-back: same weights, imagined notes cleaned up" if snaps else "")
        out += ["", f"## Runs derived from {src} ({how})", "",
                "| metric | " + " | ".join(label for _, label in cols) + " |", "|---|" + "---|" * len(cols)]
        rows = [k for k in DERIVED_PLAN] + [f"pdrift/k{k}/{q}/model" for q in ("pos_self_cm", "yaw_self_deg") for k in range(1, 11)] \
            + ["pdrift/k10/pos_cm/model", *(["drift/k1/model", "drift/k5/model"] if snaps else []), "drift/k10/model"] \
            + sorted({k for n, _ in cols for k in runs[n]["metrics"] if k.startswith("snapdiag/")
                      and ("/drift/" not in k or k.split("/")[2] in ("k1", "k5", "k10"))})
        if any(kind in ENCODER_CHANGED for _, kind, _ in kids):
            rows += DERIVED_READERS
        for k in rows:
            vals = [runs[n]["metrics"].get(k) for n, _ in cols]
            if all(v is None for v in vals):
                continue
            mark = [OLD_SEED if k.startswith("plan/") and old_seeding(runs[n]) else "" for n, _ in cols]
            out.append(f"| {k} | " + " | ".join((f"{100 * float(v):.1f}" if is_pct(k) else f"{float(v):.3f}") + t if v is not None else "–"
                                                for v, t in zip(vals, mark)) + " |")
        ref = runs[src]["metrics"]
        for n, kind, _ in kids:
            if kind in ENCODER_CHANGED:
                out += ["", f"- {n}: encoder averaged too, so readers are expected to differ (not checked)"]
                continue
            keys = [k for k in ref if k.startswith(FROZEN_PREFIXES) and k in runs[n]["metrics"]]
            # tree readers (multithreaded histogram boosting) move ~1e-4 between machines even on identical
            # notes; linear and kNN readers and health must match exactly
            bad = [k for k in keys if not _same(ref[k], runs[n]["metrics"][k], TREES_TOL if k.endswith("/trees") else 1e-6)]
            out.append("")
            if not keys:
                out.append(f"- {n}: no reader values to compare with {src}")
            elif bad:
                out.append(f"- **CHECK FAILED** {n}: {len(bad)} of {len(keys)} reader/health values differ from {src} "
                           f"although the encoder should be frozen, e.g. " + ", ".join(
                               f"{k} {ref[k]:.4f} vs {runs[n]['metrics'][k]:.4f}" for k in bad[:3]))
            else:
                out.append(f"- {n}: all {len(keys)} reader and health values equal {src}'s (encoder frozen, as intended; "
                           f"tree readers within {TREES_TOL:g}, the others exactly)")
            if n.rsplit("-", 1)[-1].startswith("snap"):
                out.append("  " + snap_line(runs[src], runs[n]))
    return out


def snap_line(src: dict, kid: dict) -> str:
    """I14 snap-back: the drift rule against the plain eval of the same checkpoint, on the same drift
    clips and planning episodes. All checked: a mismatch gets no verdict, as in eval_run.py (the plain
    eval may have been made or redone after the snap-back one)."""
    from jepa_research.snapback import comparison_problems, planning_rows, snap_verdict

    a, b = (planning_rows(r["_dir"]) if "_dir" in r and "plan/all/success" in r["metrics"] else None for r in (src, kid))
    bad = comparison_problems(src, kid, a, b)
    if bad:
        return f"drift rule vs the plain eval: **CHECK FAILED**, no verdict: {'; '.join(bad)}"
    v = snap_verdict(src["metrics"], kid["metrics"], (kid.get("snapback") or {}).get("settings"))
    checks = ["same planning episodes"] if a is not None and b is not None else []
    deltas = ", ".join(f"{k} {x:+.3f}" for k, x in v.items() if isinstance(x, float))
    tag = v["verdict"] if v["verdict"].startswith("ok") or v["verdict"].startswith("no ") else f"**{v['verdict']}**"
    return f"drift rule vs the plain eval: {tag} ({deltas})" + (f"; {'; '.join(checks)}" if checks else "")


TREES_TOL = 1e-3


def _same(a, b, tol: float = 1e-6) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol * max(1.0, abs(a))


def summarize(folder: Path) -> str:
    arms = load(folder)
    if not arms:
        return f"No */metrics.json under {folder}\n"
    names = sorted(arms)
    stats = {a: {} for a in names}
    keys = set()
    for a in names:
        for r in arms[a]:
            keys |= set(r["metrics"])
    rows = [k for k in HEADLINE if k in keys] + sorted(keys - set(HEADLINE))
    for a in names:
        for k in rows:
            stats[a][k] = mean_ci(r["metrics"].get(k) for r in arms[a])

    out = ["# Evaluation summary", "",
           "Mean ± 95% CI over seeds (t-distribution). Planning success in %. Drift: error of the imagined note "
           "k steps ahead, divided by the spread of real notes (0 = perfect, 1 = no better than the average note); "
           "copy_last = always guessing the last real note. "
           "pdrift = the same drift in physical units, so arms with differently shaped notes share one ruler: "
           "a linear reader (fitted per run on the probe episodes) turns notes into cube position and yaw, scored "
           "on clips from other held-out episodes. pos_cm = read(imagined) vs the true cube position; "
           "pos_cm/reader = read(real note) vs truth, the reader's own floor; pos_self_cm and yaw_self_deg = "
           "read(imagined) vs read(real note), the imagination alone (yaw is secondary: it is read far less well "
           "than position). In short: pos_self_cm = how much the imagination drifts (used for the drift rule); pos_cm = how "
           "wrong the imagined cube position ends up (what a planner experiences); pos_cm/reader = how well position "
           "can be read from the notes at all.", ""]
    seeds = {a: sorted(r["seed"] for r in arms[a] if r["seed"] is not None) for a in names}
    partial = [r["name"] for a in names for r in arms[a] if r.get("partial")]
    out.append("| metric | " + " | ".join(f"{a} (seeds {','.join(map(str, seeds[a]))})" if seeds[a] else a for a in names) + " |")
    out.append("|---|" + "---|" * len(names))
    for k in rows:
        pct = is_pct(k)
        # a planning mean that pools even one old-seeding score is marked
        mark = {a: OLD_SEED if k.startswith("plan/") and any(old_seeding(r) and k in r["metrics"] for r in arms[a]) else "" for a in names}
        out.append(f"| {label(k)} | " + " | ".join(fmt(*stats[a][k], pct=pct) + mark[a] for a in names) + " |")
    if any(old_seeding(r) for a in names for r in arms[a]):
        out += ["", OLD_SEED_NOTE]
    notes_file = Path(folder) / "arm_notes.json"
    notes = json.loads(notes_file.read_text()) if notes_file.exists() else {}
    if any(a in notes for a in names):
        out += ["", "## Arm notes", "", *[f"- **{a}**: {notes[a]}" for a in names if a in notes]]
    out += planning_per_run(arms)
    out += derived_runs(arms)
    out += ["", "## Drift rule (CLAUDE.md)", "", *verdicts(stats)]
    if partial:
        out += ["", f"**Mid-epoch checkpoints included:** {', '.join(partial)}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="results/phase3/eval")
    print(summarize(Path(ap.parse_args().folder)), end="")


if __name__ == "__main__":
    main()
