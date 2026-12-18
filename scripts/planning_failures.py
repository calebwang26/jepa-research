"""Where does an arm still fail at planning? Reads the per-episode files the eval writes.

    python scripts/planning_failures.py idm none

Each arm is read at seeds 0-2 from results/phase3/eval/cube-sigreg-<arm>-s<seed>/planning_episodes.csv
(the same 200 episodes for every run). Prints, for the must-move episodes (cube has to travel > 4 cm):
how many seeds solve each episode, success by distance / goal turn / start state, and what the
failures look like (cube barely moved, near miss, moved partway).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "phase3" / "eval"
SEEDS = (0, 1, 2)


def load(arm: str) -> pd.DataFrame:
    return pd.concat(
        pd.read_csv(ROOT / f"cube-sigreg-{arm}-s{s}" / "planning_episodes.csv").assign(seed=s) for s in SEEDS
    )


def solved_by(df: pd.DataFrame) -> pd.Series:
    """Number of seeds (0..3) that solve each episode."""
    return df.pivot_table(index="row", columns="seed", values="success").sum(axis=1)


def main(arms: list[str]) -> None:
    runs = {a: load(a) for a in arms}
    n = {a: solved_by(df) for a, df in runs.items()}
    base = runs[arms[0]].query("seed == 0").set_index("row")
    for a in arms:
        base[f"n_{a}"] = n[a]
    mm = base[base.move_cm > 4]
    print(f"must-move episodes: {len(mm)} of {len(base)}")
    for a in arms:
        print(f"  {a}: seeds solving each episode {n[a].loc[mm.index].value_counts().sort_index().to_dict()}")

    def table(group) -> pd.DataFrame:
        out = {"n": group.size()}
        for a in arms:
            out[f"{a} %"] = (group[f"n_{a}"].mean() / len(SEEDS) * 100).round(0)
        return pd.DataFrame(out)

    print("\nsuccess by distance the cube must move (cm)")
    print(table(mm.groupby(pd.cut(mm.move_cm, [4, 10, 15, 20, 25, 30, 60]), observed=True)).to_string())
    print("\nsuccess by goal yaw change (deg)")
    print(table(mm.groupby(pd.cut(mm.goal_yaw_change_deg, [-0.1, 5, 15, 30, 46]), observed=True)).to_string())
    for col in ("lifted_at_start", "contact_at_start"):
        print(f"\nsuccess by {col}")
        print(table(mm.groupby(col)).to_string())

    print("\nwhat the must-move failures look like (all seeds pooled)")
    for a, df in runs.items():
        f = df[(df.success == 0) & (df.move_cm > 4)]
        left = f.final_dist_cm / f.move_cm  # share of the starting distance still left at the end
        stuck = left >= 0.9  # the three groups are exclusive: stuck first, then near miss, then partway
        near = ~stuck & (f.final_dist_cm <= 8)
        partway = ~stuck & ~near
        print(f"  {a}: {len(f)} failures | cube barely moved (>= 90% of the distance left): {int(stuck.sum())} "
              f"| near miss (moved, ended within 8 cm): {int(near.sum())} | moved partway: {int(partway.sum())} "
              f"| median end distance {f.final_dist_cm.median():.1f} cm")


if __name__ == "__main__":
    main(sys.argv[1:] or ["idm", "none"])
