"""What is inside a practice recording? Hand travel, gripper closings and what they caught, cube motion: own plans against random ones.
Simulator labels only, nothing here reaches a model. usage: practice_content.py REC.npz [REC.npz ...]"""
import sys
import numpy as np
L = lambda v: np.linalg.norm(v, axis=-1)
R = []
for f in sys.argv[1:]:
    d = np.load(f, allow_pickle=False); c, h, o, k = (d[f"label_{x}"].astype(float) for x in ("cube_pos", "gripper_pos", "gripper_opening", "gripper_contact"))
    u = 100 if np.abs(h).max() < 10 else 1; c, h, k = c * u, h * u, k > .5; inb = d["label_contact_in_block"]
    gap = L(c - h); step = L(np.diff(h, axis=1)); shut = (np.diff(o, axis=1) > .15) & (o[:, 1:] > .3)   # the gripper closes clearly during the block
    empty = shut & ~k[:, 1:] & ~inb & ~k[:, :-1]; caught = shut & k[:, 1:]
    for n, s in (("first plans", d["plan"] == 0), ("all plans", np.ones(len(c), bool))):
        free = s & ~k[:, 0]
        R.append((f"{f.split('/')[-1]}: {n}", {
            "plans": int(s.sum()), "hand path per plan, cm (median)": np.median(step[s].sum(1)), "hand start to end, cm (median)": np.median(L(h[s, -1] - h[s, 0])),
            "cube moved > 3 cm, %": 100 * np.mean(L(c[s, -1] - c[s, 0]) > 3), "any contact during plan, %": 100 * np.mean((inb | k[:, 1:])[s].any(1)),
            "started without contact, plans": int(free.sum()), "  of those, contact made, %": 100 * np.mean((inb | k[:, 1:])[free].any(1)),
            "  of those, hand within 3 cm of cube at some block end, %": 100 * np.mean((gap[free, 1:] < 3).any(1)), "  closest approach, cm (median)": np.median(gap[free].min(1)),
            "plans with an empty closing, %": 100 * np.mean(empty[s].any(1)), "blocks with an empty closing": int(empty[s].sum()), "  hand-cube distance then, cm (median)": np.median(gap[:, 1:][s][empty[s]]) if empty[s].any() else float("nan"),
            "blocks where a closing ends in contact": int(caught[s].sum()), "blocks ending shut without contact, %": 100 * np.mean(((o[:, 1:] > .3) & ~k[:, 1:])[s]),
            "opening at block ends, 10/50/90%": "/".join(f"{v:.2f}" for v in np.percentile(o[s, 1:], [10, 50, 90]))}))
w = max(len(k) for k in R[0][1])
for i in range(0, len(R), 1): print(i, R[i][0])
print(" " * w, *(f"{i:>15d}" for i in range(len(R))))
for k in R[0][1]: print(f"{k:{w}s}", *(f"{(v if isinstance(v, str) else f'{v:.1f}' if isinstance(v, float) else str(v)):>15s}" for v in (r[1][k] for r in R)))
