"""The pass mark for square-trained against standard models, fixed on 2026-12-19 before seeds 1 and 2 were scored (A10G, the 200 test rows).
    pass_mark.py idm idm-ddrift            judged on all 200 rows
    pass_mark.py none none-ddrift --rows turn      the plain arm's question is the turn-needed rows only
    pass_mark.py --practice            I23, one round of practice: each idm seed's M1 against its own control 1 (fixed before
                                       idm-s1 and idm-s2 were recorded; seed 0 is the one that suggested the result)
    pass_mark.py --practice random     I23, own plans against random ones: each idm seed's M1 against its own R (practice41).
                                       "Own plans matter" needs A and B (fixed before seeds 1 and 2 were recorded with random plans)
    pass_mark.py --practice repaired51 (or repaired52)   I23b, the repaired form against its own control (510, 520). Fixed on 2026-12-19 14:41 UTC, before
                                       M1b's 200 rows were known. Named in advance: "contact, turn" not behind the control (it was +3/-10 in the old form)
                                       AMENDED 2026-12-19 15:43 UTC, after M1b was scored (+15/-8, p .21: gain mark missed) and before control 1c was: which
                                       setting goes on to the two follow-ups no longer needs a pass on seed 0. 1.0 if M1c meets its mark as written, otherwise
                                       0.5 anyway. The seed-0 verdict and the follow-ups' own A and B are unchanged
    ... --practice repaired51 --family idm-ddrift    practice on the square-trained models, against its own control: does practice add to the square's gain?
                                       Fixed on 2026-12-19 before any of its recordings was made. Clean frames throughout. Predictions: gain in no-contact
                                       starts; "contact, turn" not behind the control; far probe under 20%; near grasps from one note at least 80%.
                                       Headline beside it: practised idm-ddrift against the plain idm seed of the same number (printed last)
    none-s0, repaired 0.5 against its own control (510): one seed of the plain arm, descriptive, no verdict. Prediction written 2026-12-19 16:32 UTC, while
                                       its model was training: none-s0 hardly holds the empty-hand belief (far probe 13% held, though 79% contact), so if
                                       practice helps mainly by removing that belief, its lead over the control is under 3.5 points on all rows and not
                                       concentrated in no-contact starts. A lead of the idm size in no-contact starts would count against the explanation.
                                       (One seed's difference has a standard error near 2.5 points, so this can only lean one way or the other.)
A  seeds 1 and 2 alone (seed 0 picked the arm), each paired with the standard seed of the same number, pooled, exact two-sided sign test.
B  all three seeds: per-seed difference, mean and 95% t-interval.
Confirmed: A has both seeds ahead and p < 0.05, and B excludes zero. Not confirmed (the arm stops): A is net <= 0 or p >= 0.20.
Open: anything between; no claim, seeds 3 and 4 of both arms.
The two repaired-form practice arms (--practice repaired51|repaired52, either family) stop at three seeds only when A is net <= 0 ("not shown", never "no
effect"); everything else short of confirmed is open. Changed 2026-12-19 before any downstream score, because p >= 0.20 would stop a true 4-point gain about
one time in five (simulated: 26 discordant rows per seed, equal gain on every seed; false confirmations stay under 1%).

CANCELLED 2026-12-19, about 20:28 UTC: the five-seed check of idm against idm-ddrift below will not be run. Caleb stopped the distractor line before seeds 3
and 4 were scored (idm-ddrift-s3, -s4 were stopped in training). Status: "not evaluated at five seeds, by decision". The three-seed verdict and the dev-row
figure stand. Kept as declared, for the record; it is not an open rule.
FIVE SEEDS (--five), declared 2026-12-19 before seeds 3 and 4 of idm and idm-ddrift existed (they were in training; no score, no weights).
    pass_mark.py idm idm-ddrift --five     the three-seed verdicts stand as logged. New, both reported whatever they show:
        (a) replication on seeds 3 and 4 alone: paired, pooled, both ahead and p < 0.05;  (b) B over five seeds, on all rows and on the turn-needed rows.
        If (b) on all rows includes zero the headline becomes "confirmed at three seeds, not held at five".
        Beside it, no verdict (added 2026-12-19, before seeds 3 and 4 were trained): all five seed pairs on the 394 dev rows, pooled sign test and the
        gain with its interval from the row counts. From now on the 200-row headline is always quoted with the dev-row figure.
        Yaw drift at 10 steps, three-note (the fixed rule) and one-note form. Prediction: both new idm-ddrift seeds above the highest of the five idm seeds.
    ... --practice repaired51|repaired52 [--family idm-ddrift] --five     ONLY if the three-seed verdict printed above is OPEN ("confirmed" and "not
        shown" are final). Same setting on seeds 3 and 4, one verdict at five seeds: A' = seeds 1 to 4 pooled, p < 0.05; B' = the five-seed interval
        excludes zero. Confirmed if both, otherwise "not established at five seeds": final, no further extension. This is a second look, taken only after
        an open first look; say so wherever the result is quoted.

OTHER EPISODES (--practice repaired51 [--family idm-ddrift] --dev), committed 2026-12-19 before any practised model or control was scored on them: the 394
    dev rows, none shared with the 200 test rows' or the practice episodes. The 200-row verdict stands whatever this shows.
    "Held on dev rows": three seeds pooled, paired, exact two-sided p < 0.05, and all three seeds ahead. Otherwise the headline becomes "confirmed on the 200
    test rows, not held on the 394 dev rows". For idm-ddrift the check applies, under the same rule, only if its 200-row verdict is CONFIRMED.
    Named in advance: "contact, turn" rows, test and dev together, three seeds pooled. Behind at p < 0.05 = stated as a cost; otherwise "behind on the counts,
    not significant". Beside it, no verdict: no-contact starts, and the control against its own M0.
    What was chosen without these rows: the share (0.5), the form, the training step (lowest error on held-out practice plans). What was not: the empty-hand
    mistake itself was first seen on them, on idm-s0 (I22), so seeds 1 and 2 are the cleaner part."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as student

E = Path(__file__).resolve().parents[2] / "results/phase3/eval"
A10G_SCORED = {f"{a}-{m}-s{s}" for a in ("idm", "none") for m in ("ddrift",) for s in (1, 2)} | {f"{a}-s{s}" for a in ("idm", "idm-ddrift") for s in (3, 4)}  # scored by the queue on an A10G box


def load(run):
    p = E / f"diag/xgpu_a10g_{run}/planning_episodes_base.csv"
    if not p.exists() and run in A10G_SCORED:
        p = E / f"cube-sigreg-{run}/planning_episodes.csv"
    return pd.read_csv(p).iloc[:200].reset_index(drop=True) if p.exists() else None


def groups(d):
    m = d.move_cm > 4; t = m & (d.goal_yaw_change_deg.abs() > 5); k = d.contact_at_start == 1  # noqa: E702
    return {"all": m | True, "must": m, "turn": t, "contact, turn": t & k, "contact, no turn": m & ~t & k, "no contact, both": m & ~k,
            "no contact, turn": t & ~k, "no contact, no turn": m & ~t & ~k}


def dev_gain(pairs):
    """Beside the five-seed rule, no verdict: the same seed pairs on the 394 dev rows."""
    if any(d is None for p in pairs for d in p):
        return print("dev rows: not all five pairs scored yet")
    w = l = n = 0
    for s, (b, x) in enumerate(pairs):
        assert (b.row == x.row).all()
        B, X = b.success.astype(bool), x.success.astype(bool); i, j = int((X & ~B).sum()), int((B & ~X).sum()); w += i; l += j; n += len(b)  # noqa: E702
        print(f"  dev rows, seed {s}: {100 * X.mean():.1f} against {100 * B.mean():.1f}  +{i}/-{j}")
    print(f"dev rows, five seeds pooled: +{w}/-{l} p {binomtest(w, w + l).pvalue if w + l else 1:.2g}, gain {100 * (w - l) / n:.1f} +- {196 * (w + l - (w - l) ** 2 / n) ** .5 / n:.1f} points (from the row counts)")


def five(a, name):
    """The declared five-seed rules: see FIVE SEEDS above. Prints no verdict until every seed is scored."""
    P = [tuple(map(load, name(s))) for s in range(5)]
    missing = [s for s, (b, x) in enumerate(P) if b is None or x is None]
    if missing:
        return print(f"seeds {missing} not scored yet: no five-seed verdict")
    d, wl = {}, {}
    for s, (b, x) in enumerate(P):
        assert (b.row == x.row).all()
        B, X = b.success.astype(bool), x.success.astype(bool)
        for n, k in groups(b).items():
            wl[n, s] = int((X & ~B & k).sum()), int((B & ~X & k).sum()); d[n, s] = 100 * (X[k].mean() - B[k].mean())  # noqa: E702

    def pool(n, seeds):
        w, l = (sum(wl[n, s][i] for s in seeds) for i in (0, 1))
        return w, l, binomtest(w, w + l).pvalue if w + l else 1.0

    def interval(n):
        v = np.array([d[n, s] for s in range(5)]); h = student.ppf(.975, 4) * v.std(ddof=1) / 5 ** .5  # noqa: E702
        print(f"B, five seeds, {n}: per seed {v.round(1).tolist()}, mean {v.mean():.1f} +- {h:.1f}"); return v.mean() - h > 0  # noqa: E702
    new = (1, 2, 3, 4) if a.practice else (3, 4)
    for n in groups(P[0][0]):
        print("  {:20s} seeds {} pooled +{}/-{} p {:.2g}".format(n, "1-4" if a.practice else "3-4", *pool(n, new)))
    w, l, p = pool("all", new)
    if a.practice:
        ok = interval("all")
        print(f"A' +{w}/-{l} p {p:.3g}; second look, valid only after an OPEN three-seed verdict:", "CONFIRMED" if w > l and p < .05 and ok else "NOT ESTABLISHED AT FIVE SEEDS (final)")
    else:
        both = all(wl["all", s][0] > wl["all", s][1] for s in new)
        print(f"(a) seeds 3 and 4 alone +{w}/-{l} p {p:.3g}:", "replicated" if both and p < .05 else "not replicated")
        ok = interval("all"); interval("turn")  # noqa: E702
        print("(b)", "held at five seeds" if ok else "confirmed at three seeds, not held at five")
        dev_gain([(load_dev(name(s)[0]), load_dev(name(s)[1])) for s in range(5)])


DEV = Path.home() / "jepa-eval-logs/i22_a10g"  # reality_fitness.py record's folders, one per run
DEV_REPO = Path(__file__).resolve().parents[2] / "results/phase3/eval/diag/dev_rows"  # the same files, committed as <run>.csv


def load_dev(run):
    """The fresh recording if it is on this machine, else the committed copy. Both there but different: stop."""
    found = [p for p in (DEV / run / "record_g1_episodes.csv", DEV_REPO / f"{run}.csv") if p.exists()]
    if len(found) == 2 and found[0].read_bytes() != found[1].read_bytes():
        raise SystemExit(f"{run}: {found[0]} and {found[1]} differ")
    d = pd.read_csv(found[0]) if found else None
    if d is not None and len(d) != 394:
        raise SystemExit(f"{run}: {len(d)} dev rows, 394 expected (a resumed recording writes only its last part)")
    return d


def dev(a, name):
    P = [(load_dev(name(s)[0]), load_dev(name(s)[1]), load_dev(f"{a.family}-s{s}")) for s in range(3)]
    missing = [n for s, t in enumerate(P) for n, d in zip((*name(s), f"{a.family}-s{s}"), t) if d is None]
    if missing:
        return print("not scored on the dev rows yet: " + ", ".join(missing))
    pv = lambda w, l: binomtest(w, w + l).pvalue if w + l else 1.0  # noqa: E731

    def count(b, x, n):
        assert (b.row == x.row).all()
        B, X, k = b.success.astype(bool), x.success.astype(bool), groups(b)[n]
        return int((X & ~B & k).sum()), int((B & ~X & k).sum())
    total = lambda n, pairs: tuple(int(v) for v in np.sum([count(b, x, n) for b, x in pairs], axis=0))  # noqa: E731
    D = [(c, m) for c, m, _ in P]
    for s, (c, m, z) in enumerate(P):
        w, l = count(c, m, "all"); w0, l0 = count(z, c, "all")  # noqa: E702
        print(f"seed {s}: practised {100 * m.success.mean():.1f}, control {100 * c.success.mean():.1f} (+{w}/-{l}, p {pv(w, l):.2g}), own M0 {100 * z.success.mean():.1f} (control against it +{w0}/-{l0}, p {pv(w0, l0):.2g})")
    for n, k in groups(P[0][0]).items():
        w, l = total(n, D); print(f"  {n:20s} n {int(k.sum()):3d}  pooled +{w}/-{l}  p {pv(w, l):.2g}")  # noqa: E702
    w, l = total("all", D); ahead = all(count(c, m, "all")[0] > count(c, m, "all")[1] for c, m in D)  # noqa: E702
    print("HELD ON DEV ROWS" if ahead and w > l and pv(w, l) < .05 else "confirmed on the 200 test rows, NOT HELD on the 394 dev rows")
    T = [tuple(map(load, name(s))) for s in range(3)]
    w, l = (x + y for x, y in zip(total("contact, turn", D), total("contact, turn", T)))
    print(f"contact, turn, test and dev together: +{w}/-{l} p {pv(w, l):.2g}:", "A COST" if l > w and pv(w, l) < .05 else "behind on the counts, not significant" if l > w else "not behind")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", nargs="?"); ap.add_argument("arm", nargs="?"); ap.add_argument("--practice", nargs="?", const="control", choices=("control", "random", "repaired51", "repaired52")); ap.add_argument("--rows", default="all", choices=("all", "turn")); ap.add_argument("--family", default="idm", choices=("idm", "idm-ddrift")); ap.add_argument("--five", action="store_true"); ap.add_argument("--dev", action="store_true")  # noqa: E702
    a = ap.parse_args()
    if bool(a.practice) == bool(a.base and a.arm):
        ap.error("give BASE and ARM, or --practice")
    if a.practice == "random":
        print("Note: R practises the same random movements on every seed, so the interval in B covers training seed and episodes, not the random draw.")
    new = a.practice[8:] if (a.practice or "").startswith("repaired") else "1"; old = "41" if a.practice == "random" else new + "0"  # noqa: E702
    name = (lambda s: (f"{a.family}-s{s}-practice{old}", f"{a.family}-s{s}-practice{new}")) if a.practice else (lambda s: (f"{a.base}-s{s}", f"{a.arm}-s{s}"))
    if a.dev:
        if not (a.practice or "").startswith("repaired"):
            ap.error("--dev was declared for --practice repaired51|repaired52 only")
        return dev(a, name)
    if a.five:
        if not (a.practice or "repaired").startswith("repaired") or (not a.practice and (a.base, a.arm) != ("idm", "idm-ddrift")):
            ap.error("--five was declared for idm against idm-ddrift and for --practice repaired51|repaired52 only")
        return five(a, name)
    diff, wl, tot = {}, {}, {}
    for s in range(3):
        b, x = map(load, name(s))
        if b is None or x is None:
            print(f"seed {s}: not scored yet"); continue  # noqa: E702
        assert (b.row == x.row).all()
        B, X = b.success.astype(bool), x.success.astype(bool)
        print("{1} against {0}".format(*name(s)))
        for n, k in groups(b).items():
            w, l = int((X & ~B & k).sum()), int((B & ~X & k).sum())
            if n == a.rows:
                diff[s], wl[s] = 100 * (X[k].mean() - B[k].mean()), (w, l)
            if s:
                q = tot.setdefault(n, [0, 0]); q[0] += w; q[1] += l  # noqa: E702
            print(f"  {n:20s} n {int(k.sum()):3d}  {100 * X[k].mean():5.1f} against {100 * B[k].mean():5.1f}  +{w}/-{l}  p {binomtest(w, w + l).pvalue if w + l else 1:.2g}")
    if not {1, 2} <= set(wl):
        return print("A and B need seeds 1 and 2")
    print("seeds 1 and 2 pooled: " + "; ".join(f"{n} +{w}/-{l} (p {binomtest(w, w + l).pvalue if w + l else 1:.2g})" for n, (w, l) in tot.items()))
    w, l = (sum(wl[s][i] for s in (1, 2)) for i in (0, 1))
    p = binomtest(w, w + l).pvalue if w + l else 1.0
    print(f"A ({a.rows} rows): seeds 1 and 2 pooled +{w}/-{l}, p {p:.3g}; ahead: " + ", ".join(f"s{s} {'yes' if wl[s][0] > wl[s][1] else 'no'}" for s in (1, 2)))
    v = np.array([diff[s] for s in sorted(diff)])
    h = student.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5
    print(f"B ({a.rows} rows): per seed {v.round(1).tolist()}, mean {v.mean():.1f} +- {h:.1f}")
    if a.family != "idm":  # the headline, beside the mark
        for s in sorted(diff):  # the control is the first training on clean clips for these models: a result of its own
            c, m0 = load(name(s)[0]), load(f"{a.family}-s{s}"); C, Z = c.success.astype(bool), m0.success.astype(bool); w0, l0 = int((C & ~Z).sum()), int((Z & ~C).sum()); assert (c.row == m0.row).all()  # noqa: E702
            print(f"control against its own M0, seed {s}: {100 * C.mean():.1f} against {100 * Z.mean():.1f}  +{w0}/-{l0}  p {binomtest(w0, w0 + l0).pvalue if w0 + l0 else 1:.2g}")
        H = [100 * (load(name(s)[1]).success.mean() - load(f"idm-s{s}").success.mean()) for s in sorted(diff)]
        print(f"practised {a.family} against plain idm: per seed {np.round(H, 1).tolist()}, mean {np.mean(H):.1f} +- {student.ppf(.975, len(H) - 1) * np.std(H, ddof=1) / len(H) ** .5:.1f}")
    repaired = (a.practice or "").startswith("repaired")
    if w <= l or (p >= .20 and not repaired):
        print("NOT SHOWN: the arm stops" if repaired else "NOT CONFIRMED" + ("" if a.practice else ": the arm stops"))
    elif all(wl[s][0] > wl[s][1] for s in (1, 2)) and p < .05 and v.mean() - h > 0 and len(v) == 3:
        print("CONFIRMED")
    else:
        print("OPEN: " + ("on to seeds 3 and 4, then --five" if repaired else "goes to Caleb" if a.practice else "no claim, seeds 3 and 4 of both arms"))


if __name__ == "__main__":
    main()
