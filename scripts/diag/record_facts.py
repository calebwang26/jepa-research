"""Complete a recorder file's _episodes.csv after a resumed recording (the recorder writes only the rows its last call planned).
    record_facts.py RECORD.npz H5        rewrites <record>_episodes.csv; every row already there must be reproduced exactly
The facts depend on the recording only: the start row and the goal row 25 steps later."""
import csv
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from jepa_research.cube_planning import GOAL_OFFSET, episode_facts, write_episodes_csv  # noqa: E402

rec, h5 = Path(sys.argv[1]), sys.argv[2]
out = rec.with_name(rec.stem + "_episodes.csv")
with np.load(rec) as d:
    first = d["plan"] == 0
    o = np.argsort(d["position"][first], kind="stable")
    row, ep, st = (d[k][first][o] for k in ("row", "episode", "start_step"))
    solved = {int(r) for r in d["row"][d["success_step"] > 0]}
s = np.argsort(row)
with h5py.File(h5, "r") as f:
    def at(c, off):
        x = np.empty((len(row), *f[c].shape[1:]), f[c].dtype); x[s] = f[c][row[s] + off]; return x  # noqa: E702
    facts = episode_facts(at("observation", 0), at("privileged_block_0_yaw", 0), at("privileged_block_0_yaw", GOAL_OFFSET),
                          at("privileged_block_0_pos", 0), at("privileged_block_0_pos", GOAL_OFFSET))
old = list(csv.DictReader(open(out)))
tmp = out.with_suffix(".new.csv")
write_episodes_csv({"row": row, "episode": ep, "start_step": st, "success": np.array([int(r) in solved for r in row]), **facts}, tmp)
new = {r["row"]: r for r in csv.DictReader(open(tmp))}
bad = [r["row"] for r in old if any(r[k] != new[r["row"]][k] for k in r)]
print(f"[facts] {len(new)} rows; {len(old)} were on file, {len(old) - len(bad)} reproduced exactly")
if bad:
    i = bad[0]; sys.exit(f"differs, e.g. {[r for r in old if r['row'] == i][0]} vs {new[i]}")  # noqa: E702
tmp.replace(out)
