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
from collections import defaultdict
from pathlib import Path

# The rows of the table, in order (any other metric found is listed after them).
HEADLINE = [
    "plan/all/success", "plan/must_move/success", "plan/turn_needed/success",
    "probe/rotation_mean/linear", "probe/rotation_mean/knn", "probe/rotation_mean/trees",
    "drift/k1/model", "drift/k5/model", "drift/k10/model",
    "drift/k1/copy_last", "drift/k5/copy_last", "drift/k10/copy_last",
    "pdrift/k1/pos_cm/model", "pdrift/k5/pos_cm/model", "pdrift/k10/pos_cm/model",
    "pdrift/k10/pos_cm/copy_last", "pdrift/k10/pos_cm/reader",
    "pdrift/k1/pos_self_cm/model", "pdrift/k5/pos_self_cm/model", "pdrift/k10/pos_self_cm/model",
    "pdrift/k10/pos_self_cm/copy_last",
    "pdrift/k10/yaw_self_deg/model", "pdrift/k10/yaw_self_deg/copy_last",
    "health/effective_rank", "health/dead_slots",
    "health/redundancy/slots_r2_gt_0.9", "health/redundancy/slots_r2_gt_0.99", "health/redundancy/pairs_corr_gt_0.9",
    "health/redundancy/pcs_90", "health/redundancy/pcs_99",
    "health/redundancy/loo_pos_droppable", "health/redundancy/loo_yaw_droppable", "health/redundancy/loo_both_droppable",
]
PROBE_KEY, DRIFT_KEY, POS_DRIFT_KEY = "probe/rotation_mean/linear", "drift/k10/model", "pdrift/k10/pos_self_cm/model"
BASELINE_SUFFIXES = ("-sigreg-none", "-sigreg-idm")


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


def load(folder: Path) -> dict[str, list[dict]]:
    arms = defaultdict(list)
    for p in sorted(Path(folder).glob("*/metrics.json")):
        r = json.loads(p.read_text())
        arms[r["arm"]].append(r)
    return arms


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
        pct = k.startswith("plan/") and k.endswith("/success")
        out.append(f"| {k} | " + " | ".join(fmt(*stats[a][k], pct=pct) for a in names) + " |")
    notes_file = Path(folder) / "arm_notes.json"
    notes = json.loads(notes_file.read_text()) if notes_file.exists() else {}
    if any(a in notes for a in names):
        out += ["", "## Arm notes", "", *[f"- **{a}**: {notes[a]}" for a in names if a in notes]]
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
