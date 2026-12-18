"""I20: keep LeWM's CEM planner near actions the robot was recorded doing.

PlanAudit measured that every CEM plan is an unusual action sequence (Mahalanobis distance per 5-step
block about 10 vs about 4 for the expert's, q99 of the data 14.6) and that failed plans leave the model's
dream 18.7x the one-step error after their first block. CEM draws every one of a block's 25 numbers as
independent noise around zero, so it proposes combinations the recording never contains, exactly where the
model has never been taught what happens. Three ways to keep it in distribution, one per mode:

  cost    the planner's cost becomes model_cost + weight * ActionPrior.penalty (squared Mahalanobis / D,
          averaged over the plan's blocks). Sampling is stock CEM; only the ranking changes.
  sample  CEM starts from the data's mean block and per-number spread (instead of 0 and 1) and every
          sample is clipped to mean +/- clip * std. Still independent noise per number.
  corr    as sample, but the noise is correlated like the recorded blocks: eps @ corr_chol.T scaled by
          CEM's per-number std, so the first iteration's samples have exactly the data covariance and later
          ones keep its correlation while CEM narrows the spread.

PriorCEMSolver re-implements stable_worldmodel's CEMSolver.solve with three hooks (initial distribution,
sampling, cost). With prior=None every hook is the package's own code, and a test checks the result is
bit-identical to CEMSolver. The planner's default path does not use this class at all
(cube_planning.run_planning instantiates the stock solver unless action_prior is given).

The penalty lives in the solver, not in the model's get_cost, so PlanAudit (which calls the model's
get_cost) keeps scoring plans with the model's own cost: plan/audit/* stay in the same units as the clean
run's and only the plans being scored change.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from stable_worldmodel.solver.cem import CEMSolver
from stable_worldmodel.solver.utils import prepare_init_action

MODES = ("cost", "sample", "corr")
DEFAULT_WEIGHT = 1.0  # cost mode: typical expert block adds ~0.6, a typical CEM block ~4 (see ActionPrior)
DEFAULT_CLIP = 3.0    # sample/corr: clip at mean +/- 3 std (0 = no clipping)


@dataclass(frozen=True)
class PriorSpec:
    """What to do with the action prior. weight only for cost, clip only for sample/corr (0 = off)."""
    mode: str
    weight: float = 0.0
    clip: float = 0.0

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"action prior mode {self.mode!r}: choose one of {MODES}")
        if not (np.isfinite(self.weight) and self.weight >= 0):
            raise ValueError(f"action prior weight must be a finite number >= 0, got {self.weight}")
        if not (np.isfinite(self.clip) and self.clip >= 0):
            raise ValueError(f"action prior clip must be a finite number >= 0 (0 = off), got {self.clip}")
        if self.mode == "cost":
            if self.weight <= 0:
                raise ValueError("cost mode needs weight > 0 (weight 0 is the plain planner)")
            if self.clip:
                raise ValueError("clip is for the sampling modes (sample, corr); cost mode samples as stock CEM")
        elif self.weight:
            raise ValueError(f"weight is for cost mode; {self.mode} mode changes the sampling, not the cost")

    @classmethod
    def from_args(cls, mode: str, weight: float | None = None, clip: float | None = None) -> "PriorSpec":
        """Fill the defaults of the chosen mode (weight 1 for cost, clip 3 for sample/corr)."""
        if mode == "cost":
            return cls(mode, DEFAULT_WEIGHT if weight is None else weight, 0.0 if clip is None else clip)
        return cls(mode, 0.0 if weight is None else weight, DEFAULT_CLIP if clip is None else clip)

    def tag(self) -> str:
        return self.mode

    def as_dict(self) -> dict:
        return {"mode": self.mode, "weight": self.weight, "clip": self.clip}


class PriorCEMSolver(CEMSolver):
    """CEMSolver with an optional action prior (see the module docstring). Same constructor arguments as
    CEMSolver, plus prior (action_prior.ActionPrior) and spec (PriorSpec); both None = stock CEM."""

    def __init__(self, model, *, prior=None, spec: PriorSpec | None = None, **kw):
        super().__init__(model, **kw)
        if (prior is None) != (spec is None):
            raise ValueError("give both prior (an ActionPrior) and spec (a PriorSpec), or neither")
        self.prior, self.spec = prior, spec

    def configure(self, *, action_space, n_envs: int, config: Any) -> None:
        super().configure(action_space=action_space, n_envs=n_envs, config=config)
        if self.prior is not None and self.prior.dim != self.action_dim:
            raise ValueError(f"the action statistics have {self.prior.dim} numbers per block, the planner "
                             f"{self.action_dim} (action_block x action size): fit them with the planner's block")

    # --- the three hooks -------------------------------------------------------------------------------
    def _initial(self, info_dict: dict, init_action, total_envs: int):
        """(mean, std) of the first sampling distribution, (n, H, D) each, on self.device."""
        if self.spec is None or self.spec.mode == "cost":
            init_action = prepare_init_action(self.model, info_dict, init_action, self.horizon,
                                              n_envs=total_envs, action_dim=self.action_dim)
            mean, var = self.init_action_distrib(total_envs, init_action)
            return mean.to(self.device), var.to(self.device)
        mu, _, std, _ = self.prior.tensors(self.device, self.dtype)
        prefix = 0 if init_action is None else init_action.shape[1]
        tail = mu.expand(total_envs, self.horizon - prefix, -1)
        mean = tail if init_action is None else torch.cat([init_action.to(self.device, self.dtype), tail], 1)
        var = (self.var_scale * std).expand(total_envs, self.horizon, -1)
        return mean.clone(), var.clone()

    def _sample(self, bs: int, batch_mean, batch_var):
        """(bs, num_samples, H, D) candidates. batch_var is CEM's per-number std (the package's naming)."""
        noise = torch.randn(bs, self.num_samples, self.horizon, self.action_dim,
                            generator=self.torch_gen, device=self.device, dtype=self.dtype)
        if self.spec is not None and self.spec.mode == "corr":
            _, _, _, chol = self.prior.tensors(self.device, self.dtype)
            noise = noise @ chol.T  # each block's 25 numbers correlated like the recorded blocks
        candidates = noise * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
        if self.spec is not None and self.spec.clip > 0:
            mu, _, std, _ = self.prior.tensors(self.device, self.dtype)
            k = self.spec.clip
            candidates = torch.maximum(torch.minimum(candidates, mu + k * std), mu - k * std)
        return candidates

    def _cost(self, infos: dict, candidates):
        costs = self.model.get_cost(infos, candidates)
        if self.spec is not None and self.spec.mode == "cost":
            costs = costs + (self.spec.weight * self.prior.penalty(candidates)).to(costs.dtype)
        return costs

    # --- CEMSolver.solve, with the hooks -----------------------------------------------------------------
    @torch.inference_mode()
    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        """stable_worldmodel CEMSolver.solve (installed version), with _initial/_sample/_cost as hooks."""
        start_time = time.time()
        outputs = {'costs': [], 'mean': [], 'var': []}
        total_envs = len(next(iter(info_dict.values())))
        mean, var = self._initial(info_dict, init_action, total_envs)

        for cb in self.callbacks:
            cb.reset()

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, total_envs)
            current_bs = end_idx - start_idx
            batch_mean = mean[start_idx:end_idx]
            batch_var = var[start_idx:end_idx]

            expanded_infos = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    target_dtype = self.dtype if v_batch.is_floating_point() else None
                    v_batch = (v_batch.to(device=self.device, dtype=target_dtype).unsqueeze(1)
                               .expand(current_bs, self.num_samples, *v_batch.shape[1:]))
                elif isinstance(v, np.ndarray):
                    v_batch = np.repeat(v_batch[:, None, ...], self.num_samples, axis=1)
                expanded_infos[k] = v_batch

            final_batch_cost = None
            for cb in self.callbacks:
                cb.start_batch()

            for step in range(self.n_steps):
                candidates = self._sample(current_bs, batch_mean, batch_var)
                candidates[:, 0] = batch_mean  # the first sample is the current mean
                costs = self._cost(expanded_infos, candidates)

                assert isinstance(costs, torch.Tensor), f'Expected cost to be a torch.Tensor, got {type(costs)}'
                assert costs.ndim == 2 and costs.shape[0] == current_bs and costs.shape[1] == self.num_samples, (
                    f'Expected cost to be of shape ({current_bs}, {self.num_samples}), got {costs.shape}')

                topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = torch.arange(current_bs, device=self.device).unsqueeze(1).expand(-1, self.topk)
                topk_candidates = candidates[batch_indices, topk_inds]

                prev_mean, prev_var = batch_mean, batch_var
                batch_mean = topk_candidates.mean(dim=1)
                batch_var = topk_candidates.std(dim=1)

                for cb in self.callbacks:
                    cb(step=step, candidates=candidates, costs=costs, topk_vals=topk_vals, topk_inds=topk_inds,
                       topk_candidates=topk_candidates, mean=batch_mean, var=batch_var,
                       prev_mean=prev_mean, prev_var=prev_var)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx] = batch_var
            outputs['costs'].extend(final_batch_cost)

        outputs['actions'] = mean.detach().cpu()
        outputs['mean'] = [mean.detach().cpu()]
        outputs['var'] = [var.detach().cpu()]
        if self.callbacks:
            outputs['callbacks'] = {}
            for cb in self.callbacks:
                cb.end_solve()
                outputs['callbacks'][cb.output_key] = cb.history

        print(f'CEM solve time: {time.time() - start_time:.4f} seconds')
        return outputs


def make_prior_solver(solver_cfg: dict, model, prior, spec: PriorSpec) -> PriorCEMSolver:
    """A PriorCEMSolver with LeWM's CEM settings (third_party/le-wm/config/eval/solver/cem.yaml, resolved)."""
    kw = {k: v for k, v in dict(solver_cfg).items() if k not in ("_target_", "model")}
    target = dict(solver_cfg).get("_target_", "stable_worldmodel.solver.CEMSolver")
    if not target.endswith("CEMSolver"):
        raise ValueError(f"the action prior wraps CEM; the planner's solver is {target}")
    return PriorCEMSolver(model, prior=prior, spec=spec, **kw)
