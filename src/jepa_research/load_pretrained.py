"""Load a published LeWM checkpoint and turn recorded episodes into latents.

Output of `encode_episodes`, one row per sampled frame:
  z        the latent the planner uses (projector output, 192-d), "the note"
  cls      the ViT [CLS] token *before* the projector (to look for hidden
           collapse, P4: the note can look healthy while the layer under it isn't)
  episode  which recorded episode the frame came from (for honest probe splits)
  t        time step inside the episode
  ...      every other per-step column in the recording (e.g. proprio, state),
           which are the true values the probes try to read back
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the Blosc filter the recordings use)
import numpy as np
import torch
from torchvision.transforms import v2

# LeWM was trained on images normalized with ImageNet statistics, then resized
# to 224 (third_party/le-wm/utils.py:get_img_preprocessor). Same here, same order.
# Bookkeeping columns, and the action (an input, not something the note must hold).
_NOT_TARGETS = {"ep_len", "ep_offset", "ep_idx", "id", "step_idx", "render_time", "action"}

_IMAGENET = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_lewm(repo: str = "quentinll/lewm-tworooms", device=None) -> torch.nn.Module:
    """Download (once) and load a pretrained LeWM, in eval mode."""
    from stable_worldmodel.wm.utils import load_pretrained

    model = load_pretrained(repo)
    return model.to(device or default_device()).eval()


def random_init_like(repo: str, seed: int = 0, device=None) -> torch.nn.Module:
    """Same architecture as `repo`, freshly initialized weights (nothing loaded).

    A control: how much of what the probes find comes from training, versus
    from the architecture and the pixels alone?
    """
    from hydra.utils import instantiate
    from stable_worldmodel.data import get_cache_dir
    from stable_worldmodel.wm.utils import _resolve

    _, config = _resolve(repo, get_cache_dir(sub_folder="checkpoints"))
    torch.manual_seed(seed)
    return instantiate(config).to(device or default_device()).eval()


def preprocess(pixels: np.ndarray, img_size: int = 224) -> torch.Tensor:
    """uint8 frames (T, H, W, C) -> normalized float tensor (T, C, 224, 224)."""
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2)
    t = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(**_IMAGENET),
        v2.Resize(img_size),
    ])
    return t(x)


@torch.no_grad()
def encode_frames(model: torch.nn.Module, frames: torch.Tensor, batch: int = 256):
    """Return (z, cls) for a stack of preprocessed frames."""
    device = next(model.parameters()).device
    zs, clss = [], []
    for i in range(0, len(frames), batch):
        x = frames[i : i + batch].to(device)
        cls = model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        zs.append(model.projector(cls).cpu())
        clss.append(cls.cpu())
    return torch.cat(zs), torch.cat(clss)


def encode_episodes(
    model: torch.nn.Module,
    h5_path: str | Path,
    n_episodes: int = 500,
    stride: int = 5,
    seed: int = 0,
    pixel_key: str = "pixels",
) -> dict:
    """Encode every `stride`-th frame of `n_episodes` randomly chosen episodes.

    stride=5 matches LeWM's frameskip, so consecutive rows are one model step apart.
    """
    out: dict[str, list] = {"z": [], "cls": [], "episode": [], "t": []}
    with h5py.File(h5_path, "r") as f:
        lengths, offsets = f["ep_len"][:], f["ep_offset"][:]
        rng = np.random.default_rng(seed)
        eps = np.sort(rng.choice(len(lengths), size=min(n_episodes, len(lengths)), replace=False))
        extra = [
            k for k in f.keys()
            if k not in _NOT_TARGETS and k != pixel_key
            and f[k].shape[0] == f[pixel_key].shape[0]
            and np.issubdtype(f[k].dtype, np.number)
        ]
        for k in extra:
            out[k] = []
        for ep in eps:
            lo, n = int(offsets[ep]), int(lengths[ep])
            idx = np.arange(0, n, stride)
            z, cls = encode_frames(model, preprocess(f[pixel_key][lo : lo + n][idx]))
            out["z"].append(z)
            out["cls"].append(cls)
            out["episode"].append(np.full(len(idx), ep))
            out["t"].append(idx)
            for k in extra:
                out[k].append(f[k][lo : lo + n][idx])
    result = {k: (torch.cat(v) if k in ("z", "cls") else np.concatenate(v)) for k, v in out.items()}
    result["extra_keys"] = extra
    return result
