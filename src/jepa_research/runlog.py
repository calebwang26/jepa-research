"""Write every metric to CSV (always) and wandb (when enabled).

CSV is the record we trust: it lives next to the checkpoints and doesn't depend
on any outside service. wandb is for watching AWS runs live.

One CSV per split: train.csv (every `log_every` steps), val.csv (every epoch).
Columns are fixed by the first row written; a later row with a new key is a bug
in the caller, so it raises instead of silently dropping data.

Secrets: the wandb API key is never read from or written to our config. wandb
finds it itself (WANDB_API_KEY env var or ~/.netrc). The entity also comes from
the WANDB_ENTITY env var unless the config sets one.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import warnings
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from .lewm import LEWM_DIR, REPO_ROOT


def _git(args: list[str], cwd: Path) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_metadata() -> dict:
    """What produced this run: code versions and machine."""
    return {
        "git_commit": _git(["rev-parse", "HEAD"], REPO_ROOT),
        "git_dirty": _git(["status", "--porcelain"], REPO_ROOT) != "",
        "lewm_commit": _git(["rev-parse", "HEAD"], LEWM_DIR),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": platform.node(),
        "python": platform.python_version(),
    }


class RunLog:
    def __init__(self, run_dir: Path, cfg: DictConfig):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, tuple] = {}
        self._dropped: set[str] = set()

        OmegaConf.save(cfg, self.run_dir / "config.yaml", resolve=True)
        (self.run_dir / "meta.json").write_text(json.dumps(run_metadata(), indent=2))

        self.wandb = None
        if cfg.wandb.enabled:
            import wandb

            self.wandb = wandb.init(
                project=cfg.wandb.project,
                entity=cfg.wandb.get("entity") or os.environ.get("WANDB_ENTITY"),
                name=cfg.run_name,
                id=cfg.run_name,
                resume="allow",
                dir=str(self.run_dir),
                mode=cfg.wandb.get("mode", "online"),
                config=OmegaConf.to_container(cfg, resolve=True),
            )

    def log(self, split: str, step: int, metrics: dict) -> None:
        row = {"step": step, **{k: _scalar(v) for k, v in metrics.items()}}
        if split not in self._files:
            path = self.run_dir / f"{split}.csv"
            new = not path.exists()
            # On resume, keep the columns the file already has.
            fields = list(row) if new else next(csv.reader(open(path)))
            f = open(path, "a", newline="")
            writer = csv.DictWriter(f, fieldnames=fields)
            if new:
                writer.writeheader()
            self._files[split] = (f, writer, new)
        f, writer, new = self._files[split]
        unknown = set(row) - set(writer.fieldnames)
        if unknown and new:
            raise KeyError(f"{split}.csv: new columns {sorted(unknown)} after the header was written")
        if unknown:
            # Resuming a file an older version of the code started (a spot box relaunched on a
            # newer main): keep its columns and drop the new ones, rather than crash the run.
            if split not in self._dropped:
                warnings.warn(f"{split}.csv was started by older code: not logging {sorted(unknown)}")
                self._dropped.add(split)
            row = {k: v for k, v in row.items() if k not in unknown}
        writer.writerow(row)
        f.flush()
        if self.wandb is not None:
            self.wandb.log({f"{split}/{k}": v for k, v in row.items() if k != "step"}, step=step)

    def close(self) -> None:
        for f, *_ in self._files.values():
            f.close()
        if self.wandb is not None:
            self.wandb.finish()


def _scalar(v):
    if torch.is_tensor(v):
        return v.detach().float().item()
    return v
