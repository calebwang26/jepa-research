"""Do random-practice recordings of different models hold the same movements? usage: same_movements.py REC_A.npz REC_B.npz ..."""
import sys
import numpy as np
L = [np.load(f) for f in sys.argv[1:]]
O = [np.lexsort((d["plan"], d["row"])) for d in L]; a, o = L[0], O[0]
for f, d, q in zip(sys.argv[2:], L[1:], O[1:]):
    assert all((a[k][o] == d[k][q]).all() for k in ("row", "plan", "start_step")), "start rows differ"
    x, y = a["actions_raw"][o], d["actions_raw"][q]; same = np.abs(x - y).reshape(len(x), -1).max(1) < 1e-5
    e = np.linalg.norm(a["label_cube_pos"][o][:, -1] - d["label_cube_pos"][q][:, -1], axis=1) * 100
    print(f"{f}: {same.sum()} of {len(x)} plans have the same actions (first plans {same[a['plan'][o] == 0].mean():.1%}, second {same[a['plan'][o] == 1].mean():.1%}); "
          f"cube ends within 1 mm in {(e < .1).mean():.1%}; notes differ by {np.abs(a['z'][o] - d['z'][q]).mean():.2f} on average")
