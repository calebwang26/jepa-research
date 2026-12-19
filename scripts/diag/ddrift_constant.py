"""What is the part of the note that stays constant within an episode made of? (after ddrift_notes.py encode)
Per-episode mean notes regressed on per-episode facts (smooth map, held out by episode); each number is a share of the
note's total variance. Facts overlap (the hand follows the cube), so the rows do not add up. Simulator facts: labels only."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ddrift_notes import between, colour_curved  # noqa: E402

RUNS = ("idm-ddrift-s0", "idm-s0", "idm-s1", "idm-s2", "none-ddrift-s0", "none-s0", "none-s1", "none-s2")


def main(notes, facts, out):
    f = np.load(facts)
    ang = lambda a, m: np.concatenate([np.cos(m * a), np.sin(m * a)], 1)  # noqa: E731
    get = lambda c, w: f[f"{c}__{w}"].astype(float)  # noqa: E731
    cube, hand, joint = "privileged_block_0_pos", "proprio_effector_pos", "proprio_joint_pos"
    groups = {
        "cube position (start, mean, target)": np.concatenate([get(cube, "start")[:, :2], get(cube, "mean")[:, :2], get("privileged_target_block_pos", "start")[:, :2]], 1),
        "hand position (start, mean)": np.concatenate([get(hand, "start"), get(hand, "mean")], 1),
        "cube and target yaw": np.concatenate([ang(get("privileged_block_0_yaw", "start"), 4), ang(get("privileged_target_block_yaw", "start"), 4)], 1),
        "hand yaw, mean": ang(get("proprio_effector_yaw", "mean"), 2),
        "arm joints, mean": np.concatenate([get(joint, "mean")[:, [0, 1, 2, 3]], ang(get(joint, "mean")[:, 5:6], 1)], 1),
    }
    groups["all of these"] = np.concatenate(list(groups.values()), 1)
    res = {}
    for r in RUNS:
        d = np.load(Path(notes) / f"cube-sigreg-{r}.npz")
        ep = d["episode"]
        assert (np.unique(ep) == f["ep"]).all()
        i = np.unique(ep, return_inverse=True)[1]
        for w in ("clean", "square"):
            z = d[w].astype(float)
            res.setdefault(f"{w}/constant within an episode", {})[r] = float(between(z, ep))
            for k, x in {**groups, "square colour": None}.items():
                x = d["rgb"].astype(float) if x is None else x[i]
                res.setdefault(f"{w}/{k}", {})[r] = float(colour_curved(x, z, ep))
    Path(out).write_text(json.dumps(res, indent=1))
    print(f"{'':44s}" + "".join(f"{r:>15s}" for r in RUNS))
    for k, v in res.items():
        print(f"{k:44s}" + "".join(f"{v[r]:15.3f}" for r in RUNS))


if __name__ == "__main__":
    main(*sys.argv[1:4])
