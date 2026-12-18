"""Use LeWorldModel's own code from the pinned submodule, without editing it.

LeWM's files (`jepa.py`, `module.py`, `utils.py`, `train.py`) import each other
as top-level modules (`from module import SIGReg`), because they expect to be
run from inside their own folder. `ensure_importable()` puts that folder on
Python's search path so we can import them from anywhere.

The model architecture also comes straight from LeWM's config file
(`third_party/le-wm/config/train/model/lewm.yaml`). We only fill in the values
it asks for (`img_size`, `embed_dim`, `history_size`, action size) and apply
any overrides from our own config, e.g. a tiny model for tests. That way the
architecture we train IS LeWM's, not our copy of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
LEWM_DIR = REPO_ROOT / "third_party" / "le-wm"
LEWM_MODEL_YAML = LEWM_DIR / "config" / "train" / "model" / "lewm.yaml"


def ensure_importable() -> None:
    """Make `import jepa`, `import module`, `import utils` resolve to LeWM's files."""
    if not (LEWM_DIR / "jepa.py").exists():
        raise FileNotFoundError(
            f"{LEWM_DIR} is empty. Run: git submodule update --init"
        )
    if str(LEWM_DIR) not in sys.path:
        sys.path.insert(0, str(LEWM_DIR))


def model_config(cfg: DictConfig, action_dim: int) -> DictConfig:
    """LeWM's model config, filled in for this run.

    action_dim: size of ONE raw env action. LeWM feeds the predictor a packed
    chunk of `frameskip` actions per step, so the action encoder's input is
    frameskip * action_dim (same line as LeWM's train.py).
    """
    lewm = OmegaConf.load(LEWM_MODEL_YAML)
    scope = OmegaConf.create(
        {
            "img_size": cfg.img_size,
            "embed_dim": cfg.embed_dim,
            "history_size": cfg.history_size,
            "model": lewm,
        }
    )
    scope.model.action_encoder.input_dim = cfg.data.dataset.frameskip * action_dim
    fov = (cfg.get("data") or {}).get("fovea")
    if fov and fov.get("enabled"):
        # I07 (fovea.py): LeWM's JEPA plus a foveal second view through the same encoder. The
        # projector reads [CLS_full, CLS_fovea], so only its first layer gets wider.
        scope.model._target_ = "jepa_research.fovea.FoveaJEPA"
        scope.model.projector.input_dim = 2 * int(cfg.embed_dim)
        scope.model.crop_px, scope.model.frame_px, scope.model.out_px = int(fov.crop_px), int(fov.frame_px), int(fov.out_px)
    scope.model = OmegaConf.merge(scope.model, cfg.get("model") or {})
    resolved = OmegaConf.to_container(scope, resolve=True)["model"]
    from .contact_gate import gate_model_args  # I17 (B): the gated JEPA subclass; {} when off

    gate_args = gate_model_args(cfg)

    # I15 compass ring (streams.ring.enabled): the same parts, built as jepa_research.ring.RingJEPA.
    # Off: nothing added, the config is LeWM's exactly.
    from .regularizers.ring import model_overrides

    ring_args = model_overrides(cfg, resolved["action_encoder"]["emb_dim"])
    # Fovea, the contact gate and the ring each swap in their own JEPA subclass, written separately.
    # Two at once would silently build only the last one, so refuse the combination.
    swaps = [name for name, on in (("data.fovea", bool(fov and fov.get("enabled"))),
                                   ("predictor.contact_gate", bool(gate_args)),
                                   ("streams.ring", bool(ring_args))) if on]
    if len(swaps) > 1:
        raise ValueError(f"{' + '.join(swaps)}: each builds its own model class and they are not combined yet; enable one")
    resolved.update(gate_args)
    resolved.update(ring_args)
    return OmegaConf.create(resolved)


def build_model(model_cfg: DictConfig):
    """Instantiate LeWM's JEPA (encoder, predictor, action encoder, projectors)."""
    ensure_importable()
    from hydra.utils import instantiate

    return instantiate(model_cfg)


def sigreg_class():
    """LeWM's SIGReg, unchanged (third_party/le-wm/module.py)."""
    ensure_importable()
    from module import SIGReg

    return SIGReg
