"""The trainer's own held-out dream error (sleep.py check: dream_one_note_*, and dream_* beside it) for models whose practice run did not save it, above all
the unpractised source M0. Same clips, same code. one_note_baseline.py SOURCE_RUN OUT.json RUN_DIR...   (PYTHONPATH = a tree that has planner_form)"""
import json
import sys
from pathlib import Path

import torch

from jepa_research.sleep import SleepTrainer, planner_form, sleep_config, source_weights

src, out, runs = Path(sys.argv[1]), Path(sys.argv[2]), [Path(r) for r in sys.argv[3:]]
t = SleepTrainer(sleep_config(src, ["sleep.mode=practice", "sleep.practice.share=0", "sleep.practice.round=999", "loader.num_workers=2"]))
enc = {k: v.clone() for k, v in t.model.state_dict().items() if k.startswith(("encoder.", "projector."))}
res = {}
for r in [src, *runs]:
    sd = torch.load(source_weights(r), map_location=t.device, weights_only=False)
    assert all(torch.equal(sd[k], v) for k, v in enc.items()), f"{r}: another encoder"
    t.model.load_state_dict(sd)
    row = {k: v for k, v in t.dream_error(reuse=True).items() if k.startswith("dream")}
    row |= {k.replace("dream", "dream_one_note"): v for k, v in t.dream_error(reuse=True, roll=planner_form).items() if k.startswith("dream")}
    res[r.name] = row
    print(f"{r.name:34s} 3 notes k1 {row['dream_k1']:.4f} k5 {row['dream_k5']:.4f} mean {row['dream_mean']:.4f}   1 note k1 {row['dream_one_note_k1']:.4f} k5 {row['dream_one_note_k5']:.4f} mean {row['dream_one_note_mean']:.4f}", flush=True)
out.write_text(json.dumps(res, indent=1))
