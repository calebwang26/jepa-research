"""S5 sleep phase (I13): after training, retrain only the predictor on its own dreams.

  uv run python -m jepa_research.sleep outputs/cube-sigreg-idm-s2 [sleep.mode=nap] [sleep.k=5] [key=value ...]

Why: the planner imagines k steps ahead by feeding the predictor its own guesses, but
training only ever asked for one step from real notes. Small errors then compound
(IDM's notes drift about twice as far as plain SIGReg's by k = 10). Sleep practises
exactly what the planner does: start from 3 real notes, roll forward k steps on its
own outputs with the recorded actions, and compare every step with the real notes.

  sleep  loss = mean over steps 1..k of MSE(dreamed note, real note); gradient flows
         back through the fed-back guesses (the predictor learns to correct its own drift)
  nap    the control: same clips, same number of steps, same learning rate, but the
         ordinary one-step loss (teacher forcing) on every window of the clip. It
         separates "dreaming" from "more predictor training".

What is frozen, and why:
  - encoder + projector: no gradient and eval mode (BatchNorm on running statistics),
    so the notes are bit-for-bit the ones the planner and the readers see. They are
    fixed targets: nothing can collapse, so no SIGReg term. Checked at the end.
  - BatchNorm in the predictor head (pred_proj): eval mode too. In train mode it would
    normalise each dream step by its own batch, hiding an offset that the planner
    (eval mode, running statistics) does not hide: the loss would score a different
    function than the one that plans. Dropout stays as in training.
Trained: everything else (predictor, pred_proj's weights, action encoder): the parts
that cannot change a note.

Output: a new run folder (<run>-sleep or <run>-nap, next to the source by default) in the
trainer's own format (config.yaml, checkpoints/weights_epoch_N.pt + config.json, train.csv,
val.csv), so the eval scores it unchanged. config.yaml is the source's, plus a `sleep`
section; resume works as in training. val.csv holds the normalised dream error at steps
1..k on held-out clips, and dream_before.json the same before any sleep.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from .data import build_data, load_dataset
from .evaluation import DriftAccumulator, val_episodes
from .lewm import build_model
from .train import BASE_CONFIG, Trainer, lr_factor, pick_device, seed_everything

DEFAULTS = {
    "mode": "sleep",   # sleep | nap
    "k": 5,            # dream length (the planner's horizon); clips of history_size + k frames, both modes
    "epochs": 1,
    "max_steps": None,
    "lr_frac": 0.1,    # peak lr = lr_frac * optimizer.lr; 1% warmup then cosine to 0
    "out_dir": None,   # default: next to the source run
}


def dream(model, z: torch.Tensor, act_emb: torch.Tensor, history: int, k: int) -> torch.Tensor:
    """evaluation.open_loop with gradients (that one runs under no_grad): from the first
    `history` real notes, predict k steps, each fed the previous guesses. Same indexing as
    LeWM's rollout and the eval (tested equal). Returns (B, k, D)."""
    notes, out = z[:, :history], []
    for j in range(history, history + k):
        pred = model.predict(notes[:, -history:], act_emb[:, j - history:j])[:, -1:]
        notes = torch.cat([notes, pred], dim=1)
        out.append(pred)
    return torch.cat(out, dim=1)


def source_weights(run: Path) -> Path:
    ck = sorted((run / "checkpoints").glob("weights_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not ck:
        raise FileNotFoundError(f"{run}: no finished epoch (weights_epoch_*.pt) to sleep on")
    return ck[-1]


def sleep_config(run: Path, overrides: list[str] = ()) -> DictConfig:
    """The source run's config.yaml with a `sleep` section and the sleep run's name."""
    run = Path(run)
    cfg = OmegaConf.merge(OmegaConf.load(BASE_CONFIG), OmegaConf.load(run / "config.yaml"),
                          OmegaConf.create({"sleep": DEFAULTS}), OmegaConf.from_dotlist(list(overrides)))
    s = cfg.sleep
    if s.mode not in ("sleep", "nap"):
        raise ValueError(f"sleep.mode must be sleep or nap, got {s.mode}")
    if s.k < 1:
        raise ValueError("sleep.k must be >= 1")
    s.source, s.source_run, s.source_weights = str(run.resolve()), cfg.run_name, source_weights(run).name
    cfg.run_name = f"{s.source_run}-{s.mode}" + ("" if s.k == 5 else str(s.k))
    cfg.trainer.epochs, cfg.trainer.max_steps = s.epochs, s.max_steps
    cfg.resume = True
    return cfg


def build_sleep_data(cfg: DictConfig):
    """Clips of history_size + k frames. Held-out episodes are the SOURCE run's (its own
    clip length decides the split; longer clips could otherwise reshuffle it and leak
    held-out episodes into sleep)."""
    held_out = val_episodes(load_dataset(cfg), cfg)
    dcfg = cfg.copy()
    dcfg.num_preds = cfg.sleep.k
    for block in ("streams.prog", "surprise"):  # no later frame, no clip weights: plain clips
        if OmegaConf.select(dcfg, f"{block}.enabled"):
            OmegaConf.update(dcfg, f"{block}.enabled", False)
    return build_data(dcfg, load_dataset(dcfg), val_episodes=held_out)


class SleepTrainer(Trainer):
    """Trainer's loop, checkpoints and resume, with a frozen encoder and its own loss."""

    def __init__(self, cfg: DictConfig, data=None, run_dir: Path | None = None):
        self.cfg = cfg
        seed_everything(cfg.seed, cfg.deterministic)
        self.device = pick_device(cfg.trainer.device)
        self.amp = cfg.trainer.precision == "bf16"
        self.H, self.k, self.mode = cfg.history_size, cfg.sleep.k, cfg.sleep.mode

        self.data = data if data is not None else build_sleep_data(cfg)
        self.total_steps = cfg.trainer.epochs * len(self.data.train)
        if cfg.trainer.get("max_steps"):
            self.total_steps = min(self.total_steps, cfg.trainer.max_steps)

        src = Path(cfg.sleep.source)
        self.source_file = src / "checkpoints" / cfg.sleep.source_weights
        self.model_cfg = OmegaConf.create(json.loads((src / "checkpoints" / "config.json").read_text()))
        self.model = build_model(self.model_cfg)
        self.model.load_state_dict(torch.load(self.source_file, map_location="cpu", weights_only=False))
        self.model.to(self.device)
        for m in self.frozen():
            m.requires_grad_(False)
        self.ema, self.terms, self.cons = None, torch.nn.ModuleList(), None  # no slow averages while sleeping

        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.clip_groups = [self.params]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.optimizer.lr * cfg.sleep.lr_frac,
                                     weight_decay=cfg.optimizer.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, self.total_steps, cfg.schedule.warmup_frac))

        self.step, self.epoch, self.batch_in_epoch = 0, 0, 0
        self.events: list[tuple[str, dict]] = []
        out = Path(cfg.sleep.out_dir) if cfg.sleep.out_dir else src.parent
        self.run_dir = Path(run_dir) if run_dir else out / cfg.run_name
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.before: dict = {}

    def frozen(self):
        return self.model.encoder, self.model.projector

    def set_modes(self):
        self.model.train()
        for m in self.frozen():
            m.eval()
        for m in self.model.modules():  # pred_proj's BatchNorm: the planner's running statistics
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

    # -- the two losses ------------------------------------------------------------------
    def notes(self, batch: dict):
        """Frozen real notes (B, T, D) and the embedded actions (B, T, A), the latter trainable."""
        act = torch.nan_to_num(batch["action"], 0.0)  # NaN at sequence boundaries, as in training
        with torch.no_grad():
            info = {"pixels": batch["pixels"]}
            if "fovea_xy" in batch:  # I07: a fovea run's clips carry each frame's crop centre
                info["fovea_xy"] = batch["fovea_xy"]
            z = self.model.encode(info)["emb"]
        return z, self.model.action_encoder(act)

    def losses(self, batch: dict) -> tuple[torch.Tensor, dict]:
        z, a = self.notes(batch)
        H, k = self.H, self.k
        if z.size(1) < H + k:
            raise ValueError(f"sleep needs clips of history_size + k = {H + k} frames, got {z.size(1)}")
        if self.mode == "sleep":
            pred = dream(self.model, z, a, H, k)  # (B, k, D): each step fed the previous guesses
            per = (pred - z[:, H:H + k]).pow(2).mean(dim=(0, 2))
            logs = {f"dream_mse_k{j + 1}": per[j].detach() for j in range(k)}
            return per.mean(), logs
        # nap: the ordinary teacher-forced loss on each of the k windows of H + 1 frames
        win = [(self.model.predict(z[:, w:w + H], a[:, w:w + H]) - z[:, w + 1:w + H + 1]).pow(2).mean()
               for w in range(k)]
        return torch.stack(win).mean(), {}

    def train_step(self, batch: dict) -> dict:
        self.set_modes()
        lr = self.opt.param_groups[0]["lr"]
        with self.autocast():
            loss, logs = self.losses(batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.trainer.grad_clip)
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        logs.update(loss=loss.detach(), lr=lr, grad_norm=grad_norm)
        return logs

    # -- held-out dream error, before and after --------------------------------------------
    @torch.no_grad()
    def dream_error(self) -> dict:
        """Normalised dream error at steps 1..k on the held-out clips (the eval's drift
        measure: 0 = perfect, 1 = no better than the average note), all in eval mode."""
        self.model.eval()
        acc = DriftAccumulator(self.k)
        for batch in self.data.val:
            batch = self.to_device(batch)
            with self.autocast():
                z, a = self.notes(batch)
                pred = dream(self.model, z, a, self.H, self.k)
            acc.add(pred.float(), z[:, self.H:self.H + self.k].float(), z[:, self.H - 1].float())
        r = acc.result()
        out = {f"dream_k{j + 1}": float(r["model"][j]) for j in range(self.k)}
        out.update({f"copy_last_k{j + 1}": float(r["copy_last"][j]) for j in range(self.k)})
        out["dream_mean"] = float(np.mean(r["model"]))
        return out

    def validate(self) -> dict:
        out = self.dream_error()
        out.update({f"before/{k}": v for k, v in self.before.items() if k.startswith("dream")})
        out["loss"] = out["dream_mean"]
        return out

    def fit(self) -> dict:
        path = self.run_dir / "dream_before.json"
        if not path.exists():  # first start: score the source predictor before any sleep
            self.run_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.dream_error(), indent=2))
        self.before = json.loads(path.read_text())
        summary = super().fit()
        self.check_frozen()
        return summary

    def check_frozen(self) -> None:
        """The notes are bit-identical to the source run's: encoder and projector weights
        and BatchNorm buffers unchanged."""
        src = torch.load(self.source_file, map_location="cpu", weights_only=False)
        for name, mod in zip(("encoder", "projector"), self.frozen()):
            for key, val in mod.state_dict().items():
                if not torch.equal(val.cpu(), src[f"{name}.{key}"]):
                    raise RuntimeError(f"sleep changed {name}.{key}: the notes are no longer the source run's")


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path, help="a finished training run folder")
    ap.add_argument("overrides", nargs="*", help="key=value, e.g. sleep.mode=nap sleep.k=5")
    a = ap.parse_intermixed_args(argv)
    cfg = sleep_config(a.run, a.overrides)
    return SleepTrainer(cfg).fit()


if __name__ == "__main__":
    main()
