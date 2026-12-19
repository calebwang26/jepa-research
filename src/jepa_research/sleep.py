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
  practice (I23, practice.py)  each batch is part expert clips with the sleep loss and part the
         model's OWN plans from record files: start at the plan's real first note, imagine its 5
         blocks with the planner's own rollout, compare every block with what really happened.
         Run name <run>-practice<round>; share=0 (no plans) is its control, <run>-practice0.
         The plans are few and repeat many times, so `steps` is a maximum: every check_every steps
         the trained weights are saved and scored on held-out practice plans and held-out expert
         clips (practice_events.csv), and the run's final weights are those with the lowest held-out
         PRACTICE error (chosen_step in practice.json). Give that step to the control as stop_at: it
         then follows the same learning-rate curve for the same number of steps.
         expert_planner_share (I23b): this part of the expert clips is dreamed from ONE real note too, as
         the planner and the practice plans are. At 0 a one-note start occurs only in the model's own
         plans, so the predictor can learn "short context = a plan that misses the cube".

  python -m jepa_research.sleep outputs/<run> sleep.mode=practice sleep.practice.records=[r1.npz,r2.npz]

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
1..k on held-out clips, and dream_before.json the same before any sleep. practice adds the skill of
the dreams on the practice plans, and practice.json (which records and episodes it learned from).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from .data import build_data, load_dataset
from .evaluation import DriftAccumulator, val_episodes
from .lewm import build_model
from .practice import Practice
from .precision import PLANNER_CONTEXT, PLANNER_WINDOW, file_sha256, planner_rollout
from .train import BASE_CONFIG, Trainer, lr_factor, pick_device, seed_everything

DEFAULTS = {
    "mode": "sleep",   # sleep | nap | practice
    "k": 5,            # dream length (the planner's horizon); clips of history_size + k frames, both modes
    "epochs": 1,
    "max_steps": None,
    "lr_frac": 0.1,    # peak lr = lr_frac * optimizer.lr; 1% warmup then cosine to 0
    "out_dir": None,   # default: next to the source run
}
PRACTICE = {           # sleep.practice, present only with sleep.mode=practice
    "records": [],     # record files of the model's own plans (reality_fitness, format 2)
    "share": 0.5,      # of each batch; 0 = expert clips only: exactly sleep mode (the control)
    "expert_planner_share": 0.0,  # of the EXPERT clips: dreamed the planner's way, from one real note (I23b)
    "val_frac": 0.2,   # of the practice EPISODES, never trained on
    "steps": 4000,     # at most this many optimizer steps (replaces sleep.epochs / sleep.max_steps)
    "check_every": 500,  # save and score every this many steps; the best held-out practice error is kept
    "stop_at": None,   # stop here on the learning-rate curve of `steps` (the control: the chosen step)
    "round": None,     # number in the run name; default: the number of records (0 when share = 0)
    "episodes": [],    # written by the run, not set by hand: every episode it or its source runs were
                       # given, held-out ones included. The eval refuses to score the model on them.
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


def planner_form(model, z: torch.Tensor, act_emb: torch.Tensor, history: int, k: int) -> torch.Tensor:
    """The same k frames as `dream`, imagined as the planner does: from the one real note before them."""
    return planner_rollout(model, z[:, history - 1:], act_emb[:, history - 1:], context=PLANNER_CONTEXT, k=k,
                           window=PLANNER_WINDOW)


def source_weights(run: Path) -> Path:
    ck = sorted((run / "checkpoints").glob("weights_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if not ck:
        raise FileNotFoundError(f"{run}: no finished epoch (weights_epoch_*.pt) to sleep on")
    return ck[-1]


def sleep_config(run: Path, overrides: list[str] = ()) -> DictConfig:
    """The source run's config.yaml with a `sleep` section and the sleep run's name."""
    run = Path(run)
    src, given = OmegaConf.load(run / "config.yaml"), OmegaConf.from_dotlist(list(overrides))
    seen = list(OmegaConf.select(src, "sleep.practice.episodes") or [])  # a model keeps what its source learned from
    src.pop("sleep", None)  # the source may itself be a sleep run: its settings are not this run's
    cfg = OmegaConf.merge(OmegaConf.load(BASE_CONFIG), src, OmegaConf.create({"sleep": DEFAULTS}), given)
    s = cfg.sleep
    if s.mode not in ("sleep", "nap", "practice"):
        raise ValueError(f"sleep.mode must be sleep or nap or practice, got {s.mode}")
    if s.mode != "practice" and "practice" in s:
        raise ValueError(f"sleep.practice.* needs sleep.mode=practice, got {s.mode}")
    if s.k < 1:
        raise ValueError("sleep.k must be >= 1")
    s.source, s.source_run, s.source_weights = str(run.resolve()), cfg.run_name, source_weights(run).name
    if s.mode == "practice":
        if unknown := set(s.get("practice") or {}) - set(PRACTICE):
            raise ValueError(f"unknown sleep.practice keys: {', '.join(sorted(unknown))}")
        s.practice = OmegaConf.merge(PRACTICE, s.get("practice") or {}, {"episodes": seen})
        p = s.practice
        if not 0 <= p.share < 1:
            raise ValueError(f"sleep.practice.share must be in [0, 1), got {p.share}")
        if not 0 <= p.expert_planner_share <= 1:
            raise ValueError(f"sleep.practice.expert_planner_share must be in [0, 1], got {p.expert_planner_share}")
        if p.expert_planner_share > 0 and not planner_clips(cfg, cfg.loader.batch_size - practice_plans(cfg)):
            raise ValueError(f"sleep.practice.expert_planner_share={p.expert_planner_share} rounds to no clip of a batch")
        if p.share > 0 and not p.records:
            raise ValueError("sleep.mode=practice needs sleep.practice.records (or share=0, the control)")
        if any(OmegaConf.select(given, f"sleep.{key}") is not None for key in ("epochs", "max_steps")):
            raise ValueError("practice trains for sleep.practice.steps; sleep.epochs and sleep.max_steps do not apply")
        p.records = [str(Path(r).expanduser().resolve()) for r in p.records]
        if p.round is None:
            p.round = len(p.records) if p.share > 0 else 0
        s.max_steps = p.steps
        if p.check_every < 1 or (p.stop_at is not None and not 0 < p.stop_at <= p.steps):
            raise ValueError("sleep.practice needs check_every >= 1 and 0 < stop_at <= steps")
        # round 2 starts from <run>-practice1 and is called <run>-practice2
        cfg.run_name = re.sub(r"-practice\d+$", "", s.source_run) + f"-practice{p.round}"
        if (Path(s.out_dir) if s.out_dir else run.resolve().parent).resolve() / cfg.run_name == run.resolve():
            raise ValueError(f"this would overwrite its own source {s.source_run}: pass the records of every round so far, "
                             "or sleep.practice.round, or another sleep.out_dir")
    else:
        cfg.run_name = f"{s.source_run}-{s.mode}" + ("" if s.k == 5 else str(s.k))
        if seen:
            s.practice = {"episodes": seen}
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
    dcfg.loader.batch_size = cfg.loader.batch_size - practice_plans(cfg)  # the rest of the batch is practice
    for block in ("streams.prog", "surprise"):  # no later frame, no clip weights: plain clips
        if OmegaConf.select(dcfg, f"{block}.enabled"):
            OmegaConf.update(dcfg, f"{block}.enabled", False)
    return build_data(dcfg, load_dataset(dcfg), val_episodes=held_out)


def practice_plans(cfg: DictConfig) -> int:
    """How many of a batch's loader.batch_size examples are practice plans."""
    if cfg.sleep.get("mode") != "practice":
        return 0
    n, B = int(round(cfg.sleep.practice.share * cfg.loader.batch_size)), cfg.loader.batch_size
    if n >= B or (n == 0 and cfg.sleep.practice.share > 0):
        raise ValueError(f"sleep.practice.share={cfg.sleep.practice.share} of a batch of {B} leaves no expert clips or no plans")
    return n


def planner_clips(cfg: DictConfig, n: int) -> int:
    """How many of a batch's n expert clips are dreamed the planner's way (the first ones; clips come shuffled)."""
    return int(round(cfg.sleep.practice.expert_planner_share * n)) if cfg.sleep.get("mode") == "practice" else 0


# what makes two practice runs the same run (the records are compared by content, in practice.json)
SAME_RUN = ("seed", "data_seed", "optimizer.lr", "loader.batch_size", "sleep.mode", "sleep.source_run", "sleep.source_weights",
            "sleep.source_sha256", "sleep.k", "sleep.lr_frac", "sleep.practice.share", "sleep.practice.val_frac",
            "sleep.practice.steps", "sleep.practice.check_every", "sleep.practice.stop_at", "sleep.practice.expert_planner_share")
BEFORE_THE_KEY = {"sleep.practice.expert_planner_share": 0.0}  # what a folder written before the key existed did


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
        curve = self.total_steps
        if self.mode == "practice":  # over as many passes of the clips as it takes
            curve = int(cfg.sleep.practice.steps)
            self.total_steps = int(cfg.sleep.practice.stop_at or curve)

        src = Path(cfg.sleep.source)
        self.source_file = src / "checkpoints" / cfg.sleep.source_weights
        self.model_cfg = OmegaConf.create(json.loads((src / "checkpoints" / "config.json").read_text()))
        self.model = build_model(self.model_cfg)
        self.model.load_state_dict(torch.load(self.source_file, map_location="cpu", weights_only=False))
        self.model.to(self.device)
        for m in self.frozen():
            m.requires_grad_(False)
        self.ema, self.terms, self.cons = None, torch.nn.ModuleList(), None  # no slow averages while sleeping
        self.n_practice, self.practice = practice_plans(cfg), None
        if self.mode == "practice":
            cfg.sleep.source_sha256 = file_sha256(self.source_file)
        if self.mode == "practice" and cfg.sleep.practice.records:
            p = cfg.sleep.practice
            self.practice = Practice(list(p.records), self.model.eval(), self.k, p.val_frac, cfg.data_seed, self.device)
            if self.n_practice:
                p.episodes = sorted({*p.episodes, *self.practice.given})

        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.clip_groups = [self.params]
        self.opt = torch.optim.AdamW(self.params, lr=cfg.optimizer.lr * cfg.sleep.lr_frac,
                                     weight_decay=cfg.optimizer.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, curve, cfg.schedule.warmup_frac))

        self.step, self.epoch, self.batch_in_epoch = 0, 0, 0
        self.events: list[tuple[str, dict]] = []
        out = Path(cfg.sleep.out_dir) if cfg.sleep.out_dir else src.parent
        self.run_dir = Path(run_dir) if run_dir else out / cfg.run_name
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.before: dict = {}
        self.val_notes = None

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
        if self.mode in ("sleep", "practice"):
            n, p = z.size(0), planner_clips(self.cfg, z.size(0))  # the first p clips start from one note
            logs, expert = {}, []
            for name, roll, part in (("expert_planner", planner_form, slice(0, p)), ("dream", dream, slice(p, n))):
                if part.start < part.stop:
                    pred = roll(self.model, z[part], a[part], H, k)  # (B, k, D): each step fed the previous guesses
                    per = (pred - z[part, H:H + k]).pow(2).mean(dim=(0, 2))
                    logs.update({f"{name}_mse_k{j + 1}": per[j].detach() for j in range(k)})
                    expert.append(per.mean())
            expert = expert[0] if len(expert) == 1 else (p * expert[0] + (n - p) * expert[1]) / n
            if not self.n_practice:
                return expert, logs
            idx = self.practice.draw(self.n_practice, self.step, self.cfg.seed)
            own = (self.practice.imagine(self.model, idx) - self.practice.z[idx]).pow(2).mean(dim=(0, 2))
            logs.update({f"practice_mse_k{j + 1}": own[j].detach() for j in range(k)})
            logs.update(expert_loss=expert.detach(), practice_loss=own.mean().detach())
            m = self.n_practice  # every example, clip (in either form) or plan, counts the same
            return (n * expert + m * own.mean()) / (n + m), logs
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
        if self.mode == "practice" and (self.step % self.cfg.sleep.practice.check_every == 0 or self.step == self.total_steps):
            self.check()
        return logs

    # -- practice: which step to keep -------------------------------------------------------
    def trained_state(self) -> dict:
        return {k: v for k, v in self.model.state_dict().items() if not k.startswith(("encoder.", "projector."))}

    def step_file(self, step: int) -> Path:
        return self.ckpt_dir / f"practice_step_{step}.pt"

    def check(self) -> None:
        """Score the current weights on held-out data, and save them if they are a candidate."""
        with torch.random.fork_rng(devices=[]):  # a data loader draws a seed: training must not notice
            row = {k: v for k, v in self.dream_error(reuse=True).items() if k.startswith("dream")}
            # the same clips from one note, as the planner starts. Only a measurement: it does not choose the step
            one = self.dream_error(reuse=True, roll=planner_form)
            row.update({k.replace("dream", "dream_one_note"): v for k, v in one.items() if k.startswith("dream")})
        if self.practice is not None:
            row.update(self.practice_skill(("val",)), practice_val_error=self.practice.error(self.model, self.practice.val))
        self.events.append(("practice", row))
        if self.n_practice:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.trained_state(), self.step_file(self.step))
            checks = self.practice_file().get("held_out_practice_error", {})
            self.practice_file(held_out_practice_error={**checks, str(self.step): row["practice_val_error"]})

    def practice_file(self, **update) -> dict:
        """practice.json, after adding `update`."""
        path = self.run_dir / "practice.json"
        now = json.loads(path.read_text()) if path.exists() else {}
        if update:
            now.update(update)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(now, indent=2))
            tmp.replace(path)
        return now

    def keep_best(self) -> None:
        """The final weights: the checked step with the lowest held-out practice error."""
        errors = {int(s): e for s, e in self.practice_file()["held_out_practice_error"].items() if int(s) <= self.total_steps}
        best = min(errors, key=lambda s: (errors[s], s))
        self.model.load_state_dict({**self.model.state_dict(),
                                    **torch.load(self.step_file(best), map_location=self.device, weights_only=True)})
        self.practice_file(chosen_step=best)
        start = self.before["practice_val_error"]
        print(f"[practice] keeping step {best} of {self.total_steps}: held-out practice error {errors[best]:.4g} (before: {start:.4g})"
              + ("" if errors[best] < start else "  WARNING: no better than before practice"), flush=True)

    def practice_skill(self, parts=("val", "train")) -> dict:
        """Skill of the dreams on the practice plans at blocks 1..k, eval mode (as the planner)."""
        self.model.eval()
        return {f"practice_skill_{part}_k{j + 1}": s for part in parts
                for j, s in enumerate(self.practice.skill(self.model, getattr(self.practice, part)))}

    # -- held-out dream error, before and after --------------------------------------------
    @torch.no_grad()
    def dream_error(self, reuse: bool = False, roll=dream) -> dict:
        """Normalised dream error at steps 1..k on the held-out clips (the eval's drift
        measure: 0 = perfect, 1 = no better than the average note), all in eval mode.
        roll: dream (from history_size real notes) or planner_form (from one).
        reuse: take the clips' notes from the last pass (the encoder is frozen, so they are the same)."""
        self.model.eval()
        acc = DriftAccumulator(self.k)
        notes = self.val_notes if reuse and self.val_notes is not None else self.encoded_val()
        for z, act in notes:
            with self.autocast():
                pred = roll(self.model, z, self.model.action_encoder(act), self.H, self.k)
            acc.add(pred.float(), z[:, self.H:self.H + self.k].float(), z[:, self.H - 1].float())
        r = acc.result()
        out = {f"dream_k{j + 1}": float(r["model"][j]) for j in range(self.k)}
        out.update({f"copy_last_k{j + 1}": float(r["copy_last"][j]) for j in range(self.k)})
        out["dream_mean"] = float(np.mean(r["model"]))
        return out

    def encoded_val(self):
        """(real notes, actions) of each held-out batch; practice keeps them for its checks."""
        kept = []
        for batch in self.data.val:
            batch = self.to_device(batch)
            with self.autocast():
                pair = self.notes(batch)[0], torch.nan_to_num(batch["action"], 0.0)
            if self.mode == "practice":
                kept.append(pair)
            yield pair
        self.val_notes = kept or None

    def scores(self) -> dict:
        out = self.dream_error()
        if self.practice is not None:
            out.update(self.practice_skill(), practice_val_error=self.practice.error(self.model, self.practice.val))
        return out

    def validate(self) -> dict:
        if self.n_practice and self.step >= self.total_steps:
            self.keep_best()  # so val.csv's last row and the weights file are the kept step's
        out = self.scores()
        out.update({f"before/{k}": v for k, v in self.before.items() if k.startswith(("dream", "practice"))})
        out["loss"] = out["dream_mean"]
        return out

    def refuse_another_run(self) -> None:
        """Every start resumes what its folder holds. If that is a different run (a control given a
        practice round's number, say), it would train nothing and pass the old model off as this one."""
        path, differ = self.run_dir / "config.yaml", []
        if path.exists():
            old = OmegaConf.load(path)
            for key in SAME_RUN:
                parent, _, leaf = key.rpartition(".")
                was, now = OmegaConf.select(old, parent) if parent else old, OmegaConf.select(self.cfg, key)
                if was is None or (leaf not in was and key not in BEFORE_THE_KEY):
                    continue  # an older run
                if (before := was.get(leaf, BEFORE_THE_KEY.get(key))) != now:
                    differ.append(f"{key} was {before}, now {now}")
        elif (self.ckpt_dir / "resume.pt").exists():
            differ.append("it has a checkpoint but no config.yaml to compare with")
        elif not (self.run_dir / "practice.json").exists():
            return  # a new folder
        was = [f["sha256"] for f in self.practice_file().get("records", [])]
        if was != ([f["sha256"] for f in self.practice.files] if self.practice is not None else []):
            differ.append("the records differ")
        if differ:
            raise ValueError(f"{self.run_dir} holds a different run ({'; '.join(differ)}): "
                             "use another sleep.practice.round or sleep.out_dir")

    def note_practice(self) -> None:
        """practice.json: which records and episodes this run learned from."""
        if not self.practice_file():
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.practice_file(**self.practice.summary(trained=self.n_practice > 0))

    def fit(self) -> dict:
        if self.mode == "practice":
            self.refuse_another_run()
        if self.practice is not None:
            self.note_practice()
        path = self.run_dir / "dream_before.json"
        if not path.exists():  # first start: score the source predictor before any sleep
            self.run_dir.mkdir(parents=True, exist_ok=True)
            if self.practice is not None:
                self.model.eval()
                n = self.practice.check_reproduces(self.model, file_sha256(self.source_file))
                print(f"[practice] {len(self.practice.train)} plans to train on, {len(self.practice.val)} held out; "
                      + (f"replaying {n} recorded plans gives the recorded dreams" if n else
                         "no record was made with the source's own weights, so its dreams could not be replayed"), flush=True)
            path.write_text(json.dumps(self.scores(), indent=2))
        self.before = json.loads(path.read_text())
        summary = super().fit()
        if self.n_practice and "chosen_step" not in self.practice_file():  # stopped right after the last step
            self.epoch += 1
            self.validate()
            self.save()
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
