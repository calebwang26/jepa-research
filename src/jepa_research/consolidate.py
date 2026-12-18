"""I19 consolidation: a slowly averaged copy of the world model, for imagination.

Brain picture (complementary learning systems): a fast learner (hippocampus) follows the
most recent experience; a slow learner (neocortex) holds a smoothed version of what the fast one
learned. Here the fast learner is the ordinary model the optimizer updates; the slow learner is
an exponential moving average (EMA) of its weights, kept during training, never trained itself:

    avg <- decay * avg + (1 - decay) * fast        after every optimizer step past the start

With decay 0.9999 the copy remembers about the last 1/(1 - decay) = 10,000 steps. Averaging
weights along the training path is known to land in flatter, smoother solutions (SWA, EMA /
Polyak averaging); the question here is whether the averaged model's imagined rollouts drift
less than the last fast weights' do. Each is scored as its own model: the run itself (fast) and
a derived run folder (slow).

It rides along on any run (no arm, no run-name suffix): one training run gives both models.

What is averaged (`consolidate.what`), generically over the trained model's own parameters, so
any module a feature adds to the model (wrapped predictors, gates, extra heads inside it) is
averaged with no extra code:
  all        every parameter of the model. The notes change too, so readers (probes) move.
  predictor  every parameter except the encoder's and the projector's (the parts that decide
             the note); those are copied from the fast model. Readers stay exactly the source
             run's, so any change in planning or drift is the predictor side's.
  both       one model of each.
Loss-term heads (IDM's) are not part of the world model and are not averaged.

Buffers: BatchNorm running statistics (projector and pred_proj have BatchNorm; the ViT uses
LayerNorm) describe the activations of the weights that made them, so the fast model's do not fit
the averaged weights. Every `bn_every` steps each copy runs the current training batch through
the trainer's own forward pass (jepa_forward: works with rollout.k, streams, ...) with no
gradient, in eval mode except its averaged BatchNorm layers: no dropout, no random numbers, and
the fast model untouched, so the fast run is bit-for-bit the run without consolidation (tested).
Every other buffer is copied from the fast model.

Output: <run>/derived/<run>-cons (what=all) and/or <run>/derived/<run>-conspred, in the trainer's
format (config.yaml, checkpoints/weights_epoch_N.pt + config.json, val.csv), written at every
epoch end. It sits inside the run so `scripts/aws/train.sh pull` brings it home; `train.sh finish`
then copies it next to the source and writes its DONE after the source's. Locally:

    python -m jepa_research.consolidate export outputs/<run>

(DONE in each copy if and only if the source has one.)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from .metrics import effective_rank

NOTE_PARTS = ("encoder.", "projector.")  # parameter-name prefixes of the parts that decide the note
WHATS = {"all": ["all"], "predictor": ["predictor"], "both": ["all", "predictor"]}
KINDS = {"all": "cons", "predictor": "conspred"}


def start_step(cfg: DictConfig, total_steps: int) -> int:
    c = cfg.consolidate
    if c.get("start_step") is not None:
        return int(c.start_step)
    return int(round(float(c.start_frac) * total_steps))


def _is_bn(m) -> bool:
    return isinstance(m, torch.nn.modules.batchnorm._BatchNorm)


class Average:
    """One slow copy of the whole model: the chosen parameters are an EMA of the fast model's,
    everything else is copied from the fast model whenever the copy is used."""

    def __init__(self, model: torch.nn.Module, decay: float, part: str):
        self.decay, self.part, self.kind = decay, part, KINDS[part]
        try:
            self.model = copy.deepcopy(model).eval().requires_grad_(False)
        except Exception as e:  # noqa: BLE001
            raise TypeError(f"consolidate: the model cannot be deep-copied ({e}); this feature is not supported") from e
        self.names = [n for n, p in model.named_parameters()
                      if p.is_floating_point() and (part == "all" or not n.startswith(NOTE_PARTS))]
        if not self.names:
            raise ValueError(f"consolidate.what={part}: no parameters to average")
        avg_mods = {n.rsplit(".", 1)[0] for n in self.names}
        # BatchNorm layers whose weights are averaged: their running statistics are refreshed
        self.bn_names = {n for n, m in self.model.named_modules() if _is_bn(m) and n in avg_mods}
        self.rows: list[dict] = []  # val.csv of the derived folder, rewritten whole at every save

    def _check(self, fast: torch.nn.Module) -> dict:
        p = dict(fast.named_parameters())
        if set(p) != set(dict(self.model.named_parameters())):
            raise RuntimeError("consolidate: the model's parameters changed after the slow copy was made "
                               "(a feature that adds or replaces modules during training is not supported)")
        return p

    @torch.no_grad()
    def update(self, fast: torch.nn.Module) -> None:
        p = self._check(fast)
        mine = dict(self.model.named_parameters())
        torch._foreach_lerp_([mine[n] for n in self.names], [p[n].detach() for n in self.names], 1.0 - self.decay)

    @torch.no_grad()
    def sync(self, fast: torch.nn.Module, everything: bool = False, bn_stats: bool = False) -> None:
        """Copy from the fast model: all parameters and buffers (everything), else the parameters
        that are not averaged and every buffer except the refreshed BatchNorm statistics
        (those too with bn_stats)."""
        p = self._check(fast)
        avg = set(self.names)
        for n, q in self.model.named_parameters():
            if everything or n not in avg:
                q.copy_(p[n])
        fb = dict(fast.named_buffers())
        for n, b in self.model.named_buffers():
            if everything or bn_stats or n.rsplit(".", 1)[0] not in self.bn_names:
                b.copy_(fb[n])

    @torch.no_grad()
    def refresh_bn(self, fast: torch.nn.Module, batch: dict, cfg: DictConfig, ema) -> None:
        """Running statistics of the averaged BatchNorm layers, from one training batch through
        this copy (default momentum 0.1: about the last 10 refreshes count)."""
        from .train import jepa_forward

        self.sync(fast)
        if not self.bn_names:
            return
        mods = dict(self.model.named_modules())
        for n in self.bn_names:
            mods[n].train()
        jepa_forward(self.model, batch, cfg, ema)
        self.model.eval()

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "rows": self.rows}

    def load_state_dict(self, s: dict) -> None:
        self.model.load_state_dict(s["model"])
        self.rows = list(s.get("rows", []))


class Consolidator:
    """Every slow copy of one training run. The Trainer calls after_step (each optimizer step),
    save (epoch ends) and state_dict / load_state_dict (resume.pt). Off = never built."""

    def __init__(self, cfg: DictConfig, model: torch.nn.Module, total_steps: int):
        c = cfg.consolidate
        if c.what not in WHATS:
            raise ValueError(f"consolidate.what must be one of {list(WHATS)}, got {c.what!r}")
        decay = float(c.decay)
        if not 0.0 < decay < 1.0:
            raise ValueError(f"consolidate.decay must be in (0, 1), got {decay}")
        self.averages = [Average(model, decay, p) for p in WHATS[c.what]]
        self.start = start_step(cfg, total_steps)
        if not 0 <= self.start < max(1, total_steps):
            raise ValueError(f"consolidate start step {self.start} is not inside training (0..{total_steps - 1})")
        self.bn_every = int(c.bn_every)
        self.cfg = cfg
        self.n_updates = 0  # averaging steps so far (0 = the copies still hold the start weights)
        self.started = False

    @torch.no_grad()
    def after_step(self, fast: torch.nn.Module, step: int, batch: dict, autocast, ema=None) -> None:
        """Once per optimizer step, `step` = steps done so far (1-based)."""
        if step < self.start:
            return
        if not self.started:  # the average starts from the fast weights (as SWA does)
            for a in self.averages:
                a.sync(fast, everything=True)
            self.started = True
        else:
            for a in self.averages:
                a.update(fast)
            self.n_updates += 1
        if self.bn_every and (step - self.start) % self.bn_every == 0:
            with autocast:
                for a in self.averages:
                    a.refresh_bn(fast, batch, self.cfg, ema)

    def ready(self, fast: torch.nn.Module) -> None:
        """Before use: the fast parts up to date (before the start: a plain copy of the fast model;
        bn_every 0: the fast BatchNorm statistics)."""
        for a in self.averages:
            a.sync(fast, everything=not self.started, bn_stats=not self.bn_every)

    @torch.no_grad()
    def validate(self, a: Average, trainer) -> dict:
        """Val pred_loss and note effective rank of this copy, on the source's held-out clips (eval
        mode; no loss terms, so nothing stateful runs)."""
        from .train import jepa_forward

        loss, n, zs = 0.0, 0, []
        for batch in trainer.data.val:
            batch = trainer.to_device(batch)
            with trainer.autocast():
                fwd, pred_loss = jepa_forward(a.model, batch, trainer.cfg, trainer.ema)
            bsz = batch["pixels"].size(0)
            loss += float(pred_loss) * bsz
            n += bsz
            zs.append(fwd.emb[:, 0].float().cpu())
        return {"pred_loss": loss / max(n, 1), "z_eff_rank": effective_rank(torch.cat(zs))}

    def save(self, trainer) -> list[Path]:
        """At an epoch end: every slow copy as a derived run folder inside the source run.
        Random-number state is put back afterwards: starting a val loader draws a worker seed
        from the global generator, and the fast run must not see that."""
        self.ready(trainer.model)
        out, dev = [], trainer.device
        with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
            for a in self.averages:
                row = {"epoch": trainer.epoch, "step": trainer.step, "n_updates": self.n_updates,
                       **self.validate(a, trainer)}
                a.rows = [r for r in a.rows if r["epoch"] != trainer.epoch] + [row]
                out.append(write_derived(trainer, a, self))
        return out

    def state_dict(self) -> dict:
        return {"started": self.started, "n_updates": self.n_updates,
                "averages": {a.kind: a.state_dict() for a in self.averages}}

    def load_state_dict(self, s: dict) -> None:
        self.started, self.n_updates = s["started"], s["n_updates"]
        for a in self.averages:
            a.load_state_dict(s["averages"][a.kind])


# ----------------------------------------------------------------------------- derived folders


def derived_root(run_dir: Path) -> Path:
    return Path(run_dir) / "derived"


def write_derived(trainer, a: Average, cons: Consolidator) -> Path:
    """<run>/derived/<run>-<kind>/ in the trainer's format, so eval_run.py reads it unchanged."""
    cfg = trainer.cfg
    name = f"{cfg.run_name}-{a.kind}"
    folder = derived_root(trainer.run_dir) / f"{Path(trainer.run_dir).name}-{a.kind}"  # = name on real runs
    ck = folder / "checkpoints"
    ck.mkdir(parents=True, exist_ok=True)

    dcfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    dcfg.run_name = name
    dcfg.consolidated = {
        "source_run": cfg.run_name, "kind": a.kind, "decay": a.decay, "what": a.part,
        "n_averaged_params": len(a.names), "start_step": cons.start, "n_updates": cons.n_updates,
        "step": trainer.step, "epoch": trainer.epoch, "bn_every": cons.bn_every,
    }
    OmegaConf.save(dcfg, folder / "config.yaml")
    (ck / "config.json").write_text(json.dumps(OmegaConf.to_container(trainer.model_cfg, resolve=True), indent=2))
    tmp = ck / f"weights_epoch_{trainer.epoch}.pt.tmp"
    torch.save(a.model.state_dict(), tmp)
    tmp.replace(ck / f"weights_epoch_{trainer.epoch}.pt")
    keep = cfg.checkpoint.keep_last
    old = sorted(ck.glob("weights_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    for p in old[:-keep] if keep else []:
        p.unlink()
    with open(folder / "val.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(a.rows[0]))
        w.writeheader()
        w.writerows(a.rows)
    return folder


def export(run: Path, dest: Path | None = None) -> list[Path]:
    """Copy <run>/derived/<run>-* next to the run (or into dest), where the eval queue looks.
    DONE in each copy if and only if the source run has one. Same as `train.sh finish` does."""
    run = Path(run)
    dest = Path(dest) if dest else run.parent
    done = (run / "DONE").exists()
    out = []
    for d in sorted(derived_root(run).glob(f"{run.name}-*")):
        target = dest / d.name
        shutil.copytree(d, target, dirs_exist_ok=True)
        if done:
            (target / "DONE").touch()
        print(f"[consolidate] {d.name} -> {target}" + ("" if done else "  (source not DONE: no DONE marker)"))
        out.append(target)
    if not out:
        print(f"[consolidate] {run}: no derived folders (was consolidate.enabled on?)")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Copy a run's consolidated (slow-average) models next to it.")
    ap.add_argument("cmd", choices=["export"])
    ap.add_argument("run", type=Path, help="a training run folder, e.g. outputs/cube-sigreg-idm-s0")
    ap.add_argument("--dest", type=Path, help="default: the run's parent folder")
    a = ap.parse_args(argv)
    export(a.run, a.dest)


if __name__ == "__main__":
    main()
