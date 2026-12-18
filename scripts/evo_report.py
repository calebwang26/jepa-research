"""Is the IDM judge good enough for evo, and what has evo done so far?

  uv run python scripts/evo_report.py outputs/cube-sigreg-idm-s0

Reads only the run's CSV files, so it works on a live run or a copied folder.

1. The judge. R^2 = 1 - idm/enc_loss: the share of the real action the IDM head gets
   right (actions are z-scored, so always guessing the average scores about 0;
   on real Two-Room clips it scores 0.002-0.005, not checked on Cube). Evo does nothing
   until this passes evo.min_skill (0.2). Each train.csv row is ONE batch, so rows are averaged into bins. Validation R^2 comes from episodes never trained on:
   if it is far below the training R^2, the judge is memorizing and evo can't trust it.
2. For evo runs: what evo_events.csv says about resets (and vetoes, with dream_veto).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

LOSS = "idm/enc_loss"


def drop_replayed(df: pd.DataFrame) -> pd.DataFrame:
    """After a crash, training resumes from the last save and logs some steps again.
    Keep the last version: when the step number jumps back, drop the old rows from there on.
    Rows that share a step side by side (several resets in one round) all stay."""
    run = (df["step"].diff() < 0).cumsum()          # a step going backward = a resume
    first = df.groupby(run)["step"].min()           # where each stretch starts
    cut = first[::-1].cummin()[::-1].shift(-1, fill_value=float("inf"))  # earliest later start
    return df[df["step"] < run.map(cut)].reset_index(drop=True)


def judge_column(df: pd.DataFrame, run: Path) -> str:
    """The judge's error column: the IDM term's, or evo's own detached judge (evo.detach_judge)."""
    for c in (LOSS, "evo/judge_loss"):
        if c in df:
            return c
    raise SystemExit(f"{run}: no {LOSS} column, so this run has no IDM judge (aux_loss=idm)")


def judge_table(run: Path, bins: int) -> pd.DataFrame:
    df = drop_replayed(pd.read_csv(run / "train.csv"))
    col = judge_column(df, run)
    df["R2"] = 1 - df[col]
    if len(df) > bins:
        df["bin"] = pd.cut(df["step"], bins, labels=False)
    else:
        df["bin"] = range(len(df))
    g = df.groupby("bin")
    return pd.DataFrame({"steps": g["step"].min().astype(str) + "-" + g["step"].max().astype(str),
                         "R2": g["R2"].mean(), "min": g["R2"].min(), "max": g["R2"].max(), "rows": g.size()})


def report(run: Path, bins: int = 12) -> str:
    if not run.is_dir():
        raise SystemExit(f"{run}: no such run folder")
    log = run / "train.csv"
    if not log.exists() or log.stat().st_size == 0:  # just started, or not copied over yet
        return f"== {run.name}\n\nNo data yet (no train.csv, or it is empty)."
    cfg = OmegaConf.load(run / "config.yaml") if (run / "config.yaml").exists() else OmegaConf.create()
    gate = OmegaConf.select(cfg, "evo.min_skill", default=0.2)
    t = judge_table(run, bins)
    last = t["R2"].iloc[-1]
    out = [f"== {run.name}", "", "IDM judge, training batches (R2 = 1 - idm/enc_loss):",
           t.to_string(index=False, float_format="%.3f"), ""]
    if (run / "val.csv").exists():
        val = drop_replayed(pd.read_csv(run / "val.csv"))
        out += ["Validation (unseen episodes):"]
        out += [f"  step {int(s)}: R2 {1 - v:.3f}" for s, v in zip(val["step"], val[judge_column(val, run)])]
    else:
        out += ["Validation: none yet (written at the end of each epoch)."]
    out += ["", f"Latest bin: R2 {last:.3f}, {'ABOVE' if last >= gate else 'BELOW'} evo's gate of {gate}."]

    if OmegaConf.select(cfg, "evo.enabled", default=False):
        out += ["", "Evo:"] + events_summary(run)
    return "\n".join(out)


def events_summary(run: Path) -> list[str]:
    path = run / "evo_events.csv"
    if not path.exists():
        return ["  no resets yet (no evo_events.csv)"]
    # one slot has at most one event per step, so a second one is a replay
    ev = drop_replayed(pd.read_csv(path)).drop_duplicates(["step", "slot"], keep="last")
    if "action" not in ev:  # runs from before the dream veto
        ev["action"] = "reset"
    resets = ev[ev["action"] == "reset"]
    out = [f"  {len(resets)} resets of {resets['slot'].nunique()} different slots, "
           f"{(ev['action'] == 'spared').sum()} spared by the dream veto, steps {ev['step'].min()}-{ev['step'].max()}"]
    if len(resets):
        n = resets["slot"].value_counts()
        out += [f"  slots reset more than once: {(n > 1).sum()} (most: slot {n.index[0]}, {n.iloc[0]}x). "
                "Many repeats = reborn slots don't find a use",
                f"  at reset: median fitness {resets['fitness'].median():.4f} vs threshold "
                f"{resets['threshold'].median():.4f}, median judge R2 {resets['judge_skill'].median():.3f}"]
        if "max_cos" in resets:  # competitive evo: how new is a reborn slot's direction?
            out.append(f"  reborn direction vs existing slots: median max |cos| {resets['max_cos'].median():.3f} "
                       f"(1 = a copy of an existing slot); candidates per round {resets['n_candidates'].median():.0f}")
        if "out_share" in resets:  # span rebirth: new axes at birth, and do they survive?
            rounds = resets.drop_duplicates("step")
            out.append(f"  span: out-of-span share at birth median {resets['out_share'].median():.3f}; per round "
                       f"PCs for 99% {rounds['pcs99_before'].median():.0f} -> {rounds['pcs99_after'].median():.0f}, "
                       f"eff. rank {rounds['rank_before'].median():.1f} -> {rounds['rank_after'].median():.1f}")
            fu = ev[ev["action"] == "followup"]
            if len(fu):
                out.append(f"  span follow-up ({len(fu)} slots): out-of-span share median {fu['out_share'].median():.3f}, "
                           f"{(fu['out_share'] > 0.5).mean():.0%} still mostly a new axis (> 0.5). "
                           "Near 0 = folded back into the span")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--bins", type=int, default=12, help="how many rows the training table has")
    a = p.parse_args()
    print("\n\n".join(report(r, a.bins) for r in a.run_dirs))
