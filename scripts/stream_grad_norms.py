"""How hard does each loss pull on the encoder? Used to pick a stream block's weight.

  uv run python scripts/stream_grad_norms.py outputs/cube-sigreg-none-s0 [--init] [--batches 8] [key=value ...]

Loads the run's config.yaml and its latest weights (or fresh weights with --init),
turns every stream block on with weight 1 (prog reads its later frame per clip; pass
rollout.k=3 to also measure the rollout dream loss), and on a few training batches measures
the gradient norm, over the encoder and projector parameters only (where the
losses compete), of: the prediction loss, SIGReg, and each block's unweighted
loss. The weight that makes a block pull as hard as the prediction loss is the
median of ||g_pred|| / ||g_block|| over batches. Extra key=value arguments
override the config (e.g. a local dataset path, trainer.device=cpu).
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf

from jepa_research.regularizers.streams import resolve_streams
from jepa_research.train import BASE_CONFIG, Trainer, jepa_forward


def grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--init", action="store_true", help="fresh weights instead of the run's latest checkpoint")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_intermixed_args(argv)

    saved = OmegaConf.load(a.run / "config.yaml")
    base = OmegaConf.load(BASE_CONFIG)  # current defaults, so a run saved before streams existed gets the keys
    cfg = OmegaConf.merge(base, saved, OmegaConf.from_dotlist([
        "streams.slow.enabled=true", "streams.slow.weight=1.0",
        "streams.prog.enabled=true", "streams.prog.weight=1.0", *a.overrides]))
    resolve_streams(cfg)
    tr = Trainer(cfg, run_dir=Path(tempfile.mkdtemp()))  # nothing is written: no fit()
    if not a.init:
        ck = sorted((a.run / "checkpoints").glob("weights_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        state = torch.load(ck[-1], map_location=tr.device, weights_only=False) if ck else \
            torch.load(a.run / "checkpoints" / "resume.pt", map_location=tr.device, weights_only=False)["model"]
        tr.model.load_state_dict(state)
        print(f"weights: {ck[-1].name if ck else 'resume.pt'}")
    params = [p for n, p in tr.model.named_parameters() if n.startswith(("encoder.", "projector."))]
    blocks = [t for t in tr.terms if hasattr(t, "rank_logs")]
    sig = next((t for t in tr.terms if t.name == "sigreg"), None)

    rows = []
    for k, batch in enumerate(tr.data.train):
        if k == a.batches:
            break
        batch = tr.to_device(batch)
        with tr.autocast():
            fwd, pred = jepa_forward(tr.model, batch, cfg, tr.ema)
            fwd.terms = {t.name: t for t in tr.terms}
            row = {"pred": grad_norm(pred, params)}
            if sig is not None:
                row["sigreg(weighted)"] = grad_norm(sig(tr.model, fwd)["loss"], params)
            if "rollout_loss" in fwd.extra:  # rollout.k > 1: the dream loss over steps 2..k, unweighted
                row["rollout"] = grad_norm(fwd.extra["rollout_loss"], params)
                row["rollout value"] = float(fwd.extra["rollout_loss"].detach())
            for t in blocks:
                out = t(tr.model, fwd)
                row[t.name] = grad_norm(out["loss"], params)
                row[f"{t.name} value"] = float(out["loss"].detach())
                if t.name == "slow":
                    row["slow rest value"] = float(out["rest_slowness"])
                if t.name == "prog":
                    row["prog wrong order"], row["prog rest wrong order"] = float(out["wrong_order"]), float(out["rest_wrong_order"])
        rows.append(row)
        print({k: round(v, 4) for k, v in row.items()})
    med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    print("median:", {k: round(v, 4) for k, v in med.items()})
    for name in [t.name for t in blocks] + (["rollout"] if "rollout" in med else []):
        print(f"{name}: weight matching the prediction loss's pull = {med['pred'] / med[name]:.3g}")


if __name__ == "__main__":
    main()
