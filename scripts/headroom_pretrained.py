"""Phase 1, step 0: health check of a *published* LeWM, no training needed.

For a pretrained model AND an untrained copy of it (control), on held-out
recorded episodes:
  - effective rank and dead-slot count, on the note z AND on the layer under it
    (the ViT CLS token) to look for hidden collapse (P4)
  - linear probes for every true quantity stored in the recording (position...)
  - velocity probes, from two consecutive notes (one image can't show speed,
    but the predictor always sees several notes, so that's the fair test)

Writes results/phase1/<name>/{metrics.csv, summary.md, *.png}.

Example:
  uv run python scripts/headroom_pretrained.py --repo quentinll/lewm-tworooms \
      --h5 ~/.stable-wm/tworoom.h5 --name tworoom
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from jepa_research.load_pretrained import encode_episodes, load_lewm, random_init_like
from jepa_research.metrics import dead_slots, effective_rank, linear_probe, slot_std

# Validated default palette (dataviz skill): slot 1 blue, slot 2 orange; text inks.
C_TRAINED, C_RANDOM, INK, INK_2 = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b"


def velocity_pairs(data: dict, key: str):
    """Rows where frame t-1 of the same episode exists: features [z_{t-1}, z_t],
    targets Δkey (change over one model step) and key itself at time t."""
    ep, z, y = data["episode"], data["z"].numpy(), data[key].reshape(len(data["episode"]), -1)
    same = ep[1:] == ep[:-1]
    feats = np.concatenate([z[:-1], z[1:]], axis=1)[same]
    return feats, (y[1:] - y[:-1])[same], y[1:][same], ep[1:][same]


def informative_dims(y: np.ndarray) -> list[int]:
    """Target dims worth probing: not (nearly) constant. A column that is the same
    on >99% of frames (e.g. reward that is always 0) gives meaningless R² = 1."""
    keep = []
    for j in range(y.shape[1]):
        col = y[:, j][np.isfinite(y[:, j])]
        if len(col) == 0 or col.std() < 1e-8:
            continue
        _, counts = np.unique(col, return_counts=True)
        if counts.max() / len(col) < 0.99:
            keep.append(j)
    return keep


def state_explains_z(z: np.ndarray, state: np.ndarray, groups: np.ndarray, seed: int) -> float:
    """Reverse probe: how much of the note's variation is a (nonlinear) function of
    the true state? Predict z from the state with k-nearest-neighbours on held-out
    episodes. ~1: the note is all about the state. Well below 1: a lot of the note
    tracks something else (nuisance, noise), which is the "lossy" worry (P3)."""
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.neighbors import KNeighborsRegressor

    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(z, groups=groups))
    # Standardize each state column first: otherwise columns in big units (pixels)
    # swamp columns in small units (radians) in the neighbour distance.
    state = (state - state[tr].mean(0)) / (state[tr].std(0) + 1e-12)
    knn = KNeighborsRegressor(n_neighbors=10).fit(state[tr], z[tr])
    return float(r2_score(z[te], knn.predict(state[te]), multioutput="variance_weighted"))


def add_angle_columns(data: dict, specs: list[str]) -> list[str]:
    """For each 'key:idx[:k]' spec, add sin/cos of k * that angle column. A probe on the raw
    angle is unfair: 359° and 1° are neighbours but look far apart as numbers.
    k handles symmetric objects: a cube looks the same every 90°, so its yaw is only
    defined up to 90° and we probe sin/cos(4 * yaw)."""
    names = []
    for spec in specs:
        key, idx, *k = spec.split(":")
        k = int(k[0]) if k else 1
        a = data[key].reshape(len(data["episode"]), -1)[:, int(idx)]
        for fn in ("sin", "cos"):
            name = f"{key}{idx}_{fn}" if k == 1 else f"{key}{idx}_{fn}{k}x"
            data[name] = getattr(np, fn)(k * a)
            names.append(name)
    return names


def analyse(label: str, data: dict, rows: list, seed: int, targets: list[str], state_key: list[str] | None) -> None:
    for layer in ("z", "cls"):
        x = data[layer]
        ds = dead_slots(x)
        rows += [
            (label, layer, "effective_rank", "", "", effective_rank(x)),
            (label, layer, "dead_slots", "", "", ds["n_dead"]),
            (label, layer, "median_slot_std", "", "", ds["median_std"]),
        ]
    groups = data["episode"]
    if state_key:
        for layer in ("z", "cls"):
            state = np.concatenate([data[k].reshape(len(groups), -1) for k in state_key], axis=1)
            r2 = state_explains_z(data[layer].numpy(), state, groups, seed)
            rows.append((label, layer, "state_explains_z_r2", "+".join(state_key), "", r2))
    for key in targets:
        y_all = data[key].reshape(len(groups), -1)
        for j in informative_dims(y_all):
            y = y_all[:, j]
            for layer in ("z", "cls"):
                out = linear_probe(data[layer].numpy(), y, groups, seed=seed)
                rows.append((label, layer, "probe_r2", key, j, out["test"][0]))
                rows.append((label, layer, "probe_r2_shuffled", key, j, out["shuffled_control"][0]))
        feats, dy_all, y_now, g = velocity_pairs(data, key)
        for name, target in ((f"{key}_velocity", dy_all), (f"{key}_from2notes", y_now)):
            for j in informative_dims(target):
                out = linear_probe(feats, target[:, j], g, seed=seed)
                rows.append((label, "z_pair", "probe_r2", name, j, out["test"][0]))
                rows.append((label, "z_pair", "probe_r2_shuffled", name, j, out["shuffled_control"][0]))


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2)


def plot_spectrum_and_std(latents: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, color in (("trained", C_TRAINED), ("random init", C_RANDOM)):
        z = latents[label]
        s = torch.linalg.svdvals((z - z.mean(0)).double()).numpy()
        axes[0].plot(np.arange(1, len(s) + 1), s / s.sum(), color=color, linewidth=2, label=label)
        std = np.sort(slot_std(z).numpy())[::-1]
        axes[1].plot(np.arange(1, len(std) + 1), std / np.median(std), color=color, linewidth=2, label=label)
    axes[0].set_yscale("log")
    _style(axes[0], "Singular values of the note z (share of total)", "direction (largest first)", "share (log scale)")
    _style(axes[1], "Spread of each slot, relative to the median slot", "slot (largest first)", "std / median std")
    axes[1].axhline(0.01, color=INK_2, linewidth=1, linestyle=":")
    axes[1].text(len(std), 0.012, "dead-slot threshold", ha="right", va="bottom", fontsize=8, color=INK_2)
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "spectrum_and_slot_std.png", dpi=150)
    plt.close(fig)


def plot_probes(rows: list, out: Path) -> None:
    """Horizontal bars (target names stay readable), trained vs untrained."""
    probes = [r for r in rows if r[2] == "probe_r2" and r[1] in ("z", "z_pair")]
    targets = sorted({(r[3], int(r[4])) for r in probes}, reverse=True)
    if not targets:
        return
    y = np.arange(len(targets))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(targets) + 1.5))
    for off, (label, color) in zip((h / 2, -h / 2), (("trained", C_TRAINED), ("random init", C_RANDOM))):
        vals = [next((float(r[5]) for r in probes if r[0] == label and (r[3], int(r[4])) == t), np.nan) for t in targets]
        ax.barh(y + off, np.clip(vals, 0, None), height=h - 0.04, color=color, label=label)
    ax.set_yticks(y, [f"{k}[{j}]" for k, j in targets])
    ax.set_xlim(0, 1.0)
    _style(ax, "Linear probe R² on held-out episodes", "R² (1 = fully readable, 0 = not at all; negative shown as 0)", "")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "probes.png", dpi=150)
    plt.close(fig)


def replot(out: Path) -> None:
    """Redraw probes.png from an existing metrics.csv."""
    with open(out / "metrics.csv") as f:
        rows = [tuple(r) for r in list(csv.reader(f))[1:]]
    plot_probes(rows, out)


def write_summary(rows: list, out: Path, meta: dict) -> None:
    def get(label, layer, metric):
        return next(r[5] for r in rows if r[:3] == (label, layer, metric))

    lines = [f"# Headroom check: {meta['name']}", "",
             f"Model `{meta['repo']}`, {meta['n_frames']} frames from {meta['n_episodes']} episodes "
             f"(every {meta['stride']}th frame). Probes: 80/20 split **by episode**. Encoding took {meta['secs']:.0f}s.", "",
             "| | trained z | trained CLS | random-init z |", "|---|---|---|---|"]
    for metric in ("effective_rank", "dead_slots", "state_explains_z_r2"):
        if not any(r[2] == metric for r in rows):
            continue
        lines.append(f"| {metric} | {get('trained','z',metric):.3g} | {get('trained','cls',metric):.3g} | "
                     f"{get('random init','z',metric):.3g} |")
    lines += ["", "| target | trained z | trained CLS | random-init z | shuffled control |", "|---|---|---|---|---|"]
    for key, j in sorted({(r[3], r[4]) for r in rows if r[2] == "probe_r2" and r[0] == "trained"}):
        layer = "z_pair" if key.endswith(("_velocity", "_from2notes")) else "z"
        v = {(r[0], r[1]): r[5] for r in rows if r[2] == "probe_r2" and (r[3], r[4]) == (key, j)}
        ctl = next(r[5] for r in rows if r[2] == "probe_r2_shuffled" and r[0] == "trained" and r[1] == layer and (r[3], r[4]) == (key, j))
        cls = v.get(("trained", "cls"))
        lines.append(f"| {key}[{j}] | {v[('trained', layer)]:.3f} | {'' if cls is None else f'{cls:.3f}'} | "
                     f"{v[('random init', layer)]:.3f} | {ctl:.3f} |")
    lines += ["", "`_velocity` = change over one model step, `_from2notes` = the value itself; both read from "
              "two consecutive notes [z_{t-1}, z_t] (layer `z_pair`), like the predictor sees."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="quentinll/lewm-tworooms")
    ap.add_argument("--h5", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/phase1")
    ap.add_argument("--targets", nargs="*", help="recorded columns to probe (default: all numeric)")
    ap.add_argument("--state-key", nargs="*", help="column(s) that together hold the full true state, for the reverse probe")
    ap.add_argument("--angle", nargs="*", default=[], help="angle columns as key:idx[:k]; probed as sin/cos of k*angle (k=4 for a cube's yaw)")
    args = ap.parse_args()

    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    trained = load_lewm(args.repo)
    models = {"trained": trained, "random init": random_init_like(args.repo, seed=args.seed)}

    rows, latents = [], {}
    t0 = time.time()
    for label, model in models.items():
        data = encode_episodes(model, Path(args.h5).expanduser(), args.episodes, args.stride, args.seed)
        print(f"[{label}] encoded {len(data['z'])} frames; columns: {data['extra_keys']}", flush=True)
        latents[label] = data["z"]
        angle_cols = add_angle_columns(data, args.angle)
        targets = (args.targets or data["extra_keys"]) + angle_cols
        analyse(label, data, rows, args.seed, targets, args.state_key)
    secs = time.time() - t0

    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "layer", "metric", "target", "dim", "value"])
        w.writerows(rows)
    plot_spectrum_and_std(latents, out)
    plot_probes(rows, out)
    write_summary(rows, out, dict(name=args.name, repo=args.repo, n_frames=len(latents["trained"]),
                                  n_episodes=args.episodes, stride=args.stride, secs=secs))
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
