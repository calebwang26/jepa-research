"""I23/I22: how well a model's dream of its OWN plans matches what then happened (a recorder file plus its _episodes.csv).

    practice_skill.py RECORD.npz [RECORD.npz ...] [--out JSON]

Definitions, fixed on 2026-12-19 before any model retrained on practice was measured:
- pooled skill at the horizon: 1 - sum |dream - real|^2 / sum |real - start|^2 over plans, at block 5.
- arrives: the task counted as solved by the plan's last step.
- false arrival: a FIRST plan that does not arrive while its dream does. "The dream arrives" = its last imagined note is as
  close to the goal note as the real last notes of successful plans usually are: at or under the 90th percentile of the
  real squared distance over the must-move first plans that arrived (cube_planning.end_split's yardstick).
Groups are the contact-by-turn rows of the must-move episodes. Simulator facts are used as labels only."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def measure(path, yard=None):
    from jepa_research.cube_planning import subset_masks

    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in ("row", "plan", "episode", "z0", "zg", "zhat", "z", "success_step")}
        meta = json.loads(str(f["meta"]))
    rows = {int(r["row"]): r for r in csv.DictReader(open(Path(path).with_name(Path(path).stem + "_episodes.csv")))}
    if lost := set(d["row"].tolist()) - set(rows):
        sys.exit(f"{path}: {len(lost)} recorded rows are not in its _episodes.csv (a resumed recording?)")
    col = lambda c: np.array([float(rows[int(r)][c]) for r in d["row"]])  # noqa: E731
    sq = lambda a, b: ((a.astype(float) - b.astype(float)) ** 2).sum(-1)  # noqa: E731
    m = subset_masks(col("move_cm"), col("goal_yaw_change_deg"))
    must, turn, touch = m["must_move"], m["turn_needed"], col("contact_at_start") > 0
    first = d["plan"] == 0
    arrives = (d["success_step"] > 0) & (d["success_step"] <= 25 * (d["plan"] + 1))
    err, change = sq(d["zhat"], d["z"]), sq(d["z"], d["z0"][:, None])
    dream_end, real_end = sq(d["zhat"][:, -1], d["zg"]), sq(d["z"][:, -1], d["zg"])
    yard = float(np.quantile(real_end[first & arrives & must], .9)) if yard is None else yard
    false = first & ~arrives & (dream_end <= yard)
    g = np.random.default_rng(0)

    def skill(mask, k=-1, boot=0):
        e, c = err[mask, k], change[mask, k]
        if not len(e):
            return None
        s = 1 - e.sum() / c.sum()
        if not boot:
            return float(s)
        ids, i = np.unique(d["episode"][mask], return_inverse=True)  # episodes, not plans, are drawn
        E, C = np.bincount(i, e), np.bincount(i, c)
        w = g.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=boot)
        return [float(s), *[float(x) for x in np.percentile(1 - (w @ E) / (w @ C), [2.5, 97.5])]]

    def share(mask, boot=2000):  # of the first plans in `mask`, how many are false arrivals; episodes are drawn
        mask = mask & first
        if not mask.any():
            return None
        ids, i = np.unique(d["episode"][mask], return_inverse=True)
        F, N = np.bincount(i, false[mask]), np.bincount(i)
        w = np.random.default_rng(1).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=boot)
        return [float(F.sum() / N.sum()), *[float(x) for x in np.percentile((w @ F) / (w @ N), [2.5, 97.5])]]

    out = {"policy": meta["policy"], "plans": int(len(first)), "first_plans": int(first.sum()), "yardstick": yard,
           "skill": skill(np.ones(len(first), bool), boot=2000), "skill_first_plans": skill(first, boot=2000),
           "skill_by_block": [skill(np.ones(len(first), bool), k) for k in range(5)],
           "first_plans_that_do_not_arrive": int((first & ~arrives).sum()), "false_arrivals": int(false.sum()),
           "false_arrival_share": share(first), "groups": {}}
    for name, q in (("no contact, no turn", must & ~turn & ~touch), ("no contact, turn", must & turn & ~touch),
                    ("contact, turn", must & turn & touch), ("contact, no turn", must & ~turn & touch), ("cube need not move", ~must)):
        out["groups"][name] = {"first_plans": int((q & first).sum()), "skill_first_plans": skill(q & first, boot=2000), "skill_all_plans": skill(q),
                               "arrive": int((q & first & arrives).sum()), "false_arrivals": int((q & false).sum()), "false_arrival_share": share(q)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", type=Path)
    ap.add_argument("--yardstick", type=float, help="use this one (rounds of one encoder: M0's) instead of the record's own")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = {str(p): measure(p, a.yardstick) for p in a.records}
    ci = lambda s: "n/a" if s is None else f"{s[0]:.2f} ({s[1]:.2f} to {s[2]:.2f})"  # noqa: E731
    pc = lambda s: "n/a" if s is None else f"{s[0]:.1%} ({s[1]:.1%} to {s[2]:.1%})"  # noqa: E731
    for p, r in res.items():
        print(f"[skill] {p}\n  all plans {ci(r['skill'])}, first plans {ci(r['skill_first_plans'])}, by block {[round(s, 2) for s in r['skill_by_block']]}\n"
              f"  first plans: {r['first_plans_that_do_not_arrive']} of {r['first_plans']} do not arrive; false arrivals "
              f"{r['false_arrivals']} = {pc(r['false_arrival_share'])} (yardstick {r['yardstick']:.1f})")
        for k, q in r["groups"].items():
            print(f"    {k:20s} n {q['first_plans']:4d}  skill of first plans {ci(q['skill_first_plans']):24s} arrive {q['arrive']:4d}  false arrivals {q['false_arrivals']:3d} = {pc(q['false_arrival_share'])}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
