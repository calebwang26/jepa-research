"""I07 "look where you act": a sharp second view of the frame, centred on the robot's hand.

Why: on Cube the cube is only ~10-15 px across in the 224 px frame, so LeWM's ViT-tiny (14 px
patches) sees it in about one patch, and its turn (yaw) is close to invisible at that resolution
(plain SIGReg: cube-yaw probe R^2 about -0.14). The brain's answer is the fovea: sharp vision
only in a small spot, pointed where the hand is acting. Here each frame also yields a small crop
(default 64 x 64 px of the 224 frame) around the gripper, enlarged to the encoder's input size,
so the cube spans ~3-4 patches instead of one.

Where to look: the robot's own hand position (proprio_effector_pos in the recording; the live
effector position in the simulator) projected into the image with the fixed camera matrix P.
The robot knows where its own hand is, so this uses no privileged cube information.

How the note is made (FoveaJEPA, a subclass of LeWM's JEPA):
    full frame  --encoder-->  CLS_full  (192)
    fovea crop  --encoder-->  CLS_fov   (192)   same encoder, same weights
    projector( [CLS_full, CLS_fov] )  ->  note (192)
Only the projector's first layer gets wider (384 inputs instead of 192). The note keeps its size,
so the predictor, the losses, the probes and the planner see the same 192 numbers as before.
Cost: two encoder passes per frame instead of one (~2x encoder compute and activation memory;
less with fovea.out_px < img_size, e.g. 112 = a quarter of the patches).

The crop is cut inside the model, from the already-normalised frame, at a centre given per frame
as `fovea_xy` (x, y as fractions 0..1 of the frame width/height). So training, eval and planning
share one crop function; each only has to supply the hand position of its frames:
  training  FrameClips adds fovea_xy (T, 2) from proprio_effector_pos at the clip's rows
  eval      encode_frames_h5 and the drift clips read the same column
  planning  PlanningFovea adds fovea_xy from the simulator's live hand position, and
            goal_fovea_xy from the goal row's RECORDED hand position (LeWM's get_cost renames
            goal_* keys when it encodes the goal image)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig

from .lewm import ensure_importable

MODEL_TARGET = "jepa_research.fovea.FoveaJEPA"
SUFFIX = "-fovea"
# OGBench's state observation stores the hand as (effector_pos - centre) * 10 in dims 12:15
# (stable_worldmodel cube_env.compute_observation). Fallback when no proprio column is there.
OBS_EFFECTOR = slice(12, 15)
OBS_CENTER = np.array([0.425, 0.0, 0.0])
OBS_SCALE = 10.0


def enabled(cfg: DictConfig) -> bool:
    f = cfg.get("data", {}).get("fovea") if cfg.get("data") else None
    return bool(f and f.get("enabled"))


def run_suffix(cfg: DictConfig) -> str:
    return SUFFIX if enabled(cfg) else ""


# ----------------------------------------------------------------------------- camera maths


def camera_matrix(pos, xyaxes, fovy_deg: float, width: int, height: int) -> np.ndarray:
    """3x4 projection P of a MuJoCo camera: [u, v, 1] ~ P @ [x, y, z, 1], with u, v in pixels of
    the rendered image (u to the right, v DOWN, (0, 0) = top-left corner of the top-left pixel).

    MuJoCo cameras look along their -z axis; xyaxes gives the camera's x (right) and y (up) axes
    in world coordinates (MuJoCo orthonormalises them, so do we); fovy is the vertical field of
    view. Scaled so P[2, 3] = 1."""
    pos = np.asarray(pos, float)
    xa, ya = np.asarray(xyaxes[:3], float), np.asarray(xyaxes[3:], float)
    x = xa / np.linalg.norm(xa)
    y = ya - (ya @ x) * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    f = (height / 2) / np.tan(np.radians(fovy_deg) / 2)
    K = np.array([[f, 0, width / 2], [0, -f, height / 2], [0, 0, 1.0]])  # image v grows downward
    Rt = np.stack([x, y, -z])  # world -> camera, depth = distance along the viewing direction
    P = K @ np.hstack([Rt, -Rt @ pos[:, None]])
    return P / P[2, 3]


def project(P, xyz) -> np.ndarray:
    """World points (..., 3) -> pixel coordinates (..., 2)."""
    P = np.asarray(P, float)
    xyz = np.asarray(xyz, float)
    h = xyz @ P[:, :3].T + P[:, 3]
    return h[..., :2] / h[..., 2:3]


def clamp_center(xy: np.ndarray | torch.Tensor, crop_frac: float):
    """Move crop centres (fractions 0..1 of the frame) just enough that a square crop of side
    crop_frac (also a fraction of the frame) lies entirely inside the frame."""
    h = crop_frac / 2
    if torch.is_tensor(xy):
        return xy.clamp(h, 1 - h)
    return np.clip(xy, h, 1 - h)


def foveate(pixels: torch.Tensor, xy: torch.Tensor, crop_frac: float, out_px: int) -> torch.Tensor:
    """Cut a square crop of side crop_frac (fraction of the frame) centred at xy (N, 2, fractions
    of the frame) out of each image (N, C, H, W), resampled bilinearly to (N, C, out_px, out_px).
    Centres are clamped so the crop never leaves the frame (no padding is ever sampled)."""
    n = pixels.size(0)
    xy = clamp_center(xy.to(device=pixels.device, dtype=pixels.dtype).reshape(n, 2), crop_frac)
    theta = torch.zeros(n, 2, 3, device=pixels.device, dtype=pixels.dtype)
    theta[:, 0, 0] = theta[:, 1, 1] = crop_frac      # grid_sample works in [-1, 1] frame units
    theta[:, :, 2] = 2 * xy - 1
    grid = F.affine_grid(theta, (n, pixels.size(1), out_px, out_px), align_corners=False)
    return F.grid_sample(pixels, grid, mode="bilinear", padding_mode="border", align_corners=False)


class Fovea:
    """Where to look, per frame: the hand position projected with P, as fractions of the frame,
    clamped so the crop fits.

    P          3x4 camera matrix into frames of frame_px x frame_px pixels (configs/cube.yaml)
    crop_px    side of the crop, in pixels of that frame
    offset     added to the hand position (world metres) before projecting; 0 = look at the hand
    column     the recording's column with the hand position (world metres)"""

    def __init__(self, P, frame_px: int = 224, crop_px: int = 64, out_px: int = 224, offset=(0.0, 0.0, 0.0),
                 column: str = "proprio_effector_pos"):
        self.P = np.asarray(P, float).reshape(3, 4)
        self.frame_px, self.crop_px, self.out_px = int(frame_px), int(crop_px), int(out_px)
        if not 0 < self.crop_px <= self.frame_px:
            raise ValueError(f"data.fovea.crop_px must be in 1..frame_px ({self.frame_px}), got {crop_px}")
        self.offset = np.asarray(offset, float).reshape(3)
        self.column = column

    @property
    def crop_frac(self) -> float:
        return self.crop_px / self.frame_px

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "Fovea | None":
        if not enabled(cfg):
            return None
        f = cfg.data.fovea
        if f.get("P") is None:
            raise ValueError("data.fovea.enabled needs data.fovea.P, the camera matrix (set in configs/cube.yaml)")
        return cls(np.array(f.P, float), f.frame_px, f.crop_px, f.out_px, tuple(f.offset), f.column)

    def xy(self, effector_pos) -> np.ndarray:
        """Hand positions (..., 3) in metres -> crop centres (..., 2), fractions 0..1, clamped."""
        uv = project(self.P, np.asarray(effector_pos, float) + self.offset)
        return clamp_center(uv / self.frame_px, self.crop_frac).astype(np.float32)

    def inside(self, xyz, xy) -> np.ndarray:
        """Is each world point (..., 3) inside the crop centred at xy (..., 2)? (a diagnostic:
        how often the cube's centre is in the fovea)"""
        uv = project(self.P, xyz) / self.frame_px
        return (np.abs(uv - np.asarray(xy)) <= self.crop_frac / 2).all(-1)


def effector_from_obs(obs) -> np.ndarray:
    """Hand position in metres from OGBench's state observation (..., >=15)."""
    return np.asarray(obs, float)[..., OBS_EFFECTOR] / OBS_SCALE + OBS_CENTER


def effector_from_info(info: dict, prefix: str = "") -> np.ndarray:
    """The hand position from a stable-worldmodel info dict. prefix "" = the current observation
    (the simulator's live 'proprio/effector_pos'), "goal_" = the goal row of the recording."""
    keys = ("proprio_effector_pos",) if prefix else ("proprio/effector_pos", "proprio_effector_pos")
    for k in keys:
        if prefix + k in info:
            return np.asarray(info[prefix + k], float)
    if prefix + "observation" in info:
        return effector_from_obs(info[prefix + "observation"])
    raise KeyError(f"no hand position in the planner's info dict (looked for {[prefix + k for k in keys]} "
                   f"and {prefix}observation); keys: {sorted(info)}")


class PlanningFovea:
    """Adds the fovea centres to the planner's info dict (stable-worldmodel World infos, all
    (n_envs, history, ...)): fovea_xy from the live hand position of each frame, and goal_fovea_xy
    from the goal row's recorded hand position. LeWM's get_cost encodes the goal from the goal_*
    keys with the prefix dropped, so the goal image is foveated at the goal's own hand position."""

    def __init__(self, fovea: Fovea):
        self.f = fovea

    def __call__(self, info: dict) -> dict:
        out = dict(info)
        out["fovea_xy"] = self.f.xy(effector_from_info(info))
        if "goal" in info:
            out["goal_fovea_xy"] = self.f.xy(effector_from_info(info, "goal_"))
        return out


# ----------------------------------------------------------------------------- the model


ensure_importable()
from jepa import JEPA  # noqa: E402  (LeWM's, third_party/le-wm/jepa.py)


class FoveaJEPA(JEPA):
    """LeWM's JEPA with a foveal second view. The projector must take 2 * embed_dim inputs
    (lewm.model_config sets that when data.fovea.enabled). Every encode() needs `fovea_xy`
    next to `pixels`: (B, T, 2), fractions of the frame."""

    def __init__(self, encoder, predictor, action_encoder, projector=None, pred_proj=None,
                 crop_px: int = 64, frame_px: int = 224, out_px: int = 224):
        super().__init__(encoder, predictor, action_encoder, projector, pred_proj)
        self.crop_frac = float(crop_px) / float(frame_px)
        self.out_px = int(out_px)

    def cls_features(self, pixels: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """pixels (N, C, H, W), normalised; xy (N, 2) -> [CLS_full, CLS_fovea] (N, 2 * D)."""
        fov = foveate(pixels, xy, self.crop_frac, self.out_px)
        if fov.shape[-2:] == pixels.shape[-2:]:  # one encoder pass over both views
            cls = self.encoder(torch.cat([pixels, fov]), interpolate_pos_encoding=True).last_hidden_state[:, 0]
            full, fovea = cls.chunk(2)
        else:
            full = self.encoder(pixels, interpolate_pos_encoding=True).last_hidden_state[:, 0]
            fovea = self.encoder(fov, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        return torch.cat([full, fovea], dim=-1)

    def encode(self, info):
        if "fovea_xy" not in info:
            raise KeyError("this world model has a fovea (I07): encode() needs info['fovea_xy'] (B, T, 2), the "
                           "crop centre of every frame, next to info['pixels'] (see jepa_research/fovea.py)")
        pixels = info["pixels"].float()
        b, t = pixels.shape[:2]
        xy = info["fovea_xy"]
        if tuple(xy.shape) != (b, t, 2):
            raise ValueError(f"fovea_xy must be (B, T, 2) = ({b}, {t}, 2), got {tuple(xy.shape)}")
        flat = rearrange(pixels, "b t ... -> (b t) ...")
        emb = self.projector(self.cls_features(flat, xy.reshape(b * t, 2)))
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info


def cls_features(model, pixels: torch.Tensor, xy: torch.Tensor | None = None) -> torch.Tensor:
    """What the projector reads, for any model: the CLS token (plain LeWM) or [CLS_full, CLS_fovea]."""
    if isinstance(model, FoveaJEPA):
        return model.cls_features(pixels, xy)
    return model.encoder(pixels, interpolate_pos_encoding=True).last_hidden_state[:, 0]
