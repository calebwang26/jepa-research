"""Is the nap's drift drop a BatchNorm train/eval gap? (no training)

During joint training the projector's (and pred_proj's) BatchNorm normalise with the batch's own
statistics; the planner, the readers and the drift eval run in eval mode (running statistics), and
sleep.py retrains the predictor on exactly those eval-mode notes. If that mismatch is what the nap
fixes, the ORIGINAL model's prediction error should be clearly lower when notes and predictions are
computed the way training saw them (BatchNorm in train mode) than the way the eval sees them.

For each mode, on the same held-out clips as the drift eval (val episodes, data_seed + 2):
  eval       projector eval, pred_proj eval   (what the eval/planner use; = drift/k*/model)
  train      projector train, pred_proj train (what joint training optimised)
  proj_train projector train, pred_proj eval
  pp_train   projector eval, pred_proj train
normalised open-loop error at k = 1..K (same normalisation as drift/k*), plus how far train-mode
notes sit from eval-mode notes (normalised the same way). Running statistics are never updated
(momentum 0). Dropout stays off (the predictor otherwise in eval mode).

  python scripts/diag/bn_gap.py --run /scratch/outputs/cube-sigreg-idm-s2 --clips 512 --batch 128
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def set_bn(module, train: bool):
    for m in module.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train(train)
            m.momentum = 0.0  # never touch the running statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--clips", type=int, default=512)
    ap.add_argument("--batch", type=int, default=128, help="clips per batch (BatchNorm sees batch x frames)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from omegaconf import OmegaConf

    import jepa_research.evaluation as ev
    from jepa_research.data import load_dataset, prepare_pixels

    cfg = OmegaConf.load(Path(a.run) / "config.yaml")
    if cfg.get("surprise"):
        cfg.surprise.enabled = False
    dev = torch.device(a.device)
    model, info = ev.load_model(str(ev.pick_checkpoint(Path(a.run))), dev)
    n_bn = sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    base = load_dataset(cfg)
    val_eps = ev.val_episodes(base, cfg)
    dcfg = cfg.copy()
    dcfg.num_preds = a.k
    long = load_dataset(dcfg)
    idx = ev.drift_clip_indices(long, val_eps, a.clips, cfg.data_seed + 2)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(long, idx.tolist()), batch_size=a.batch,
                                         shuffle=False, num_workers=int(cfg.loader.num_workers))
    H = int(cfg.history_size)
    modes = {"eval": (False, False), "train": (True, True), "proj_train": (True, False), "pp_train": (False, True)}
    acc = {m: ev.DriftAccumulator(a.k) for m in modes}
    note_gap, note_n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            px = batch["pixels"].to(dev)
            px = prepare_pixels(px, int(cfg.img_size)) if px.dtype == torch.uint8 else px
            act = torch.nan_to_num(batch["action"].to(dev).float(), 0.0)
            embs = {}
            for name, (proj_train, pp_train) in modes.items():
                model.eval()
                set_bn(model.projector, proj_train)
                set_bn(model.pred_proj, pp_train)
                inf = {"pixels": px, "action": act}
                if "fovea_xy" in batch:
                    inf["fovea_xy"] = batch["fovea_xy"].to(dev)
                inf = model.encode(inf)
                emb, act_emb = inf["emb"], inf["act_emb"]
                pred = ev.open_loop(model, emb, act_emb, H, a.k)
                acc[name].add(pred, emb[:, H:H + a.k], emb[:, H - 1])
                embs[name] = emb
            note_gap += float((embs["train"] - embs["eval"]).double().pow(2).sum(-1).sum())
            note_n += embs["eval"].shape[0] * embs["eval"].shape[1]
    model.eval()
    res = {"run": Path(a.run).name, "clips": len(idx), "batch": a.batch, "batchnorm_layers": n_bn}
    for name in modes:
        r = acc[name].result()
        res[name] = {"k": [round(float(x), 5) for x in r["model"]], "copy_last_k1": float(r["copy_last"][0]),
                     "spread": float(r["spread"])}
    res["note_gap_train_vs_eval"] = note_gap / note_n / res["eval"]["spread"]  # normalised like drift
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
