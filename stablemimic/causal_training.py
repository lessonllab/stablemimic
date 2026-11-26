"""Restrict a native SuperMimic GenCoord motion actor to causal inputs."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

import torch
from supermimic.models import _CudaGraphNormalization
from supermimic.representations import NUM_GOAL_FRAMES

from stablemimic.causal_teacher import repeat_current_goal
from stablemimic.task import POLICY_JOINTS

if TYPE_CHECKING:
    from supermimic.models import MultiEncoderAE


JOINTS = len(POLICY_JOINTS)
JOINT_GOAL = 2 * JOINTS
ROTATION_GOAL = 6
CURRENT_GOAL = JOINT_GOAL + ROTATION_GOAL
NATIVE_GOAL = NUM_GOAL_FRAMES * CURRENT_GOAL
REP_STATE = 10 + 2 * JOINTS


def current_motion_goal(goal: torch.Tensor) -> torch.Tensor:
    """Read [q_ref(29), dq_ref(29), pelvis-relative Rot6D(6)] for slot zero."""
    if goal.shape[-1] == CURRENT_GOAL:
        return goal
    if goal.shape[-1] != NATIVE_GOAL:
        raise ValueError(f"Expected a {CURRENT_GOAL}- or {NATIVE_GOAL}-channel motion goal")
    rotation = NUM_GOAL_FRAMES * JOINT_GOAL
    return torch.cat((goal[..., :JOINT_GOAL], goal[..., rotation:rotation + ROTATION_GOAL]), dim=-1)


def _repeat(goal: torch.Tensor) -> torch.Tensor:
    return repeat_current_goal(current_motion_goal(goal), num_frames=NUM_GOAL_FRAMES)


class _CurrentMotionNormalizer(_CudaGraphNormalization):
    def forward(self, goal: torch.Tensor) -> torch.Tensor:
        # Only current-slot values and statistics participate, including after
        # a compatible checkpoint is loaded through the native state_dict.
        current = current_motion_goal(goal)
        center = current_motion_goal(self._mean)
        std = current_motion_goal(self._std)
        return _repeat((current - center) / (std + self.eps))

    @torch.jit.unused
    @torch.no_grad()
    def update(self, goal: torch.Tensor) -> None:
        super().update(_repeat(goal))
        self._clear_future_statistics()

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._clear_future_statistics()

    @torch.no_grad()
    def _clear_future_statistics(self) -> None:
        for buffer in (self._mean, self._var, self._std):
            buffer.copy_(_repeat(buffer))


class _HiddenHeightNormalizer(_CudaGraphNormalization):
    def __init__(self, shape: int, *, height: float, **kwargs):
        super().__init__(shape, **kwargs)
        self.height = height

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        visible = (state[..., 1:] - self._mean[..., 1:]) / (self._std[..., 1:] + self.eps)
        return torch.cat((torch.zeros_like(state[..., :1]), visible), dim=-1)

    @torch.jit.unused
    @torch.no_grad()
    def update(self, state: torch.Tensor) -> None:
        fixed_height = torch.full_like(state[..., :1], self.height)
        super().update(torch.cat((fixed_height, state[..., 1:]), dim=-1))
        self._clear_height_statistics()

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._clear_height_statistics()

    @torch.no_grad()
    def _clear_height_statistics(self) -> None:
        self._mean[..., 0].fill_(self.height)
        self._var[..., 0].zero_()
        self._std[..., 0].zero_()


def _replace_normalizer(original, cl, width: int, **kwargs):
    buffer = original._mean
    new = cl(width, eps=original.eps, until=original.until, **kwargs).to(device=buffer.device, dtype=buffer.dtype)
    new.load_state_dict(original.state_dict())
    return new.train(original.training)


def constrain_causal_motion_actor(actor: MultiEncoderAE, *, hide_root_height: bool = False,
                                  root_height: float = 0.0) -> MultiEncoderAE:
    """Install actor-local constraints before a runner first uses or captures the actor.

    Collection and imagination share the native actor forward. Both the
    forward and running statistics consume the same restricted inputs. The
    native motion encoder and decoder preserve their shapes and checkpoint
    keys. Apply this function again when restoring a checkpoint for causal
    training or evaluation, using the same height setting.
    """
    if actor.obs_dim != REP_STATE:
        raise ValueError(f"Requires the {REP_STATE}-channel native G1 GenCoord state")
    active = [spec for spec, fraction in zip(actor.task_specs, actor._slot_fractions, strict=True) if fraction > 0]
    if len(active) != 1 or active[0].name != "motion" or active[0].goal_dim != NATIVE_GOAL:
        raise ValueError("Causal GenCoord requires the native motion-only actor")
    if not isfinite(root_height):
        raise ValueError("The constant root height must be finite")

    existing = actor.obs_normalizer
    if isinstance(existing, _HiddenHeightNormalizer) and (not hide_root_height or existing.height != root_height):
        raise ValueError("Configure a fresh actor to change an already installed root-height constraint")
    motion = actor.goal_normalizers["motion"]
    if not isinstance(motion, _CurrentMotionNormalizer):
        actor.goal_normalizers["motion"] = _replace_normalizer(motion, _CurrentMotionNormalizer, NATIVE_GOAL)
    if hide_root_height and not isinstance(existing, _HiddenHeightNormalizer):
        actor.obs_normalizer = _replace_normalizer(existing, _HiddenHeightNormalizer, REP_STATE, height=root_height)
    return actor

