"""merge_step.py RUN STEP OUTRUN: full weights = the run s own final file with the retrained part taken from practice_step_<STEP>.pt.
Checked by rebuilding the chosen step, which must equal the final file exactly."""
import json, shutil, sys, torch
from pathlib import Path
run, step, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); L = lambda p: torch.load(p, map_location="cpu", weights_only=False)
full = L(run / "checkpoints/weights_epoch_1.pt"); chosen = json.load(open(run / "practice.json"))["chosen_step"]
def merge(s):
    part = L(run / f"checkpoints/practice_step_{s}.pt"); part = part.get("state_dict", part) if isinstance(part, dict) else part
    assert set(part) <= set(full), sorted(set(part) - set(full))[:3]; return {**full, **part}, len(part)
a, n = merge(chosen); assert all(torch.equal(a[k], full[k]) for k in full); b, _ = merge(step); d = sum(not torch.equal(b[k], full[k]) for k in full)
(out / "checkpoints").mkdir(parents=True, exist_ok=True); shutil.copy(run / "config.yaml", out); shutil.copy(run / "checkpoints/config.json", out / "checkpoints"); torch.save(b, out / "checkpoints/weights_epoch_1.pt")
print(f"step {chosen} rebuilt exactly; {n} of {len(full)} tensors are retrained; step {step} differs in {d}")
