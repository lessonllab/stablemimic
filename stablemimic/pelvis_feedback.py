"""Add current pelvis-relative feedback to the causal native actor only."""

from __future__ import annotations

from math import isfinite

import torch
from torch import nn

from stablemimic.causal_teacher import repeat_current_goal
from stablemimic.task import POLICY_JOINTS


JOINTS = len(POLICY_JOINTS)
GOAL_FRAMES = 10
NATIVE_GOAL_DIM = GOAL_FRAMES * (2 * JOINTS + 6)
POSITION_DIM = 3
POSITION_GOAL_DIM = NATIVE_GOAL_DIM + POSITION_DIM


class PelvisPositionFeedback(nn.Module):
    """Apply a bounded raw native-action residual from measured-frame XYZ."""

    def __init__(self, *, max_action_delta: float = 0.5, position_scale: float = 0.75):
        super().__init__()
        if not all(isfinite(value) and value > 0 for value in (max_action_delta, position_scale)):
            raise ValueError("Feedback bounds and position scales must be finite and positive")
        self.linear = nn.Linear(POSITION_DIM, JOINTS, bias=False)
        nn.init.zeros_(self.linear.weight)
        self.register_buffer("action_bound", torch.tensor(max_action_delta))
        self.register_buffer("position_scale", torch.tensor(position_scale))

    def forward(self, position_error: torch.Tensor) -> torch.Tensor:
        features = (position_error / self.position_scale).tanh()
        return self.action_bound * self.linear(features).tanh()


def motion_goal_with_pelvis_error(goal: torch.Tensor, relative_pelvis_position: torch.Tensor) -> torch.Tensor:
    """Append current XYZ to the repeated current command in an explicit actor-only goal."""
    from stablemimic.causal_training import current_motion_goal

    if relative_pelvis_position.shape != (*goal.shape[:-1], POSITION_DIM):
        raise ValueError("Use one current pelvis-relative XYZ for each motion goal")
    current = repeat_current_goal(current_motion_goal(goal), num_frames=GOAL_FRAMES)
    return torch.cat((current, relative_pelvis_position), dim=-1)


def _actor_inputs(obs_td):
    goal = obs_td["goal_motion"]
    if goal.shape[-1] != POSITION_GOAL_DIM:
        raise ValueError(f"The pelvis-feedback actor requires an explicit {POSITION_GOAL_DIM}-channel motion goal")
    native_goal, xyz = goal.split((NATIVE_GOAL_DIM, POSITION_DIM), dim=-1)
    inputs = obs_td.clone(recurse=False)
    inputs.set("goal_motion", native_goal)
    return inputs, xyz


def install_pelvis_feedback(actor, representation=None, *, max_action_delta: float = 0.5,
                            position_scale: float = 0.75) -> PelvisPositionFeedback:
    """Install before creating the official actor optimizer and compiled rollout.

    First constrain the actor to current commands and hide absolute height. To
    warm-start from a causal checkpoint, load its base weights before installing.
    To restore a feedback checkpoint, install before loading the full state dict.
    A supplied representation is shared by real collection and the world model.
    """
    from stablemimic.causal_training import _CurrentMotionNormalizer, _HiddenHeightNormalizer

    if (not isinstance(actor.goal_normalizers["motion"], _CurrentMotionNormalizer)
            or not isinstance(actor.obs_normalizer, _HiddenHeightNormalizer)):
        raise ValueError("Constrain the native actor to current motion and hidden absolute height before adding feedback")
    if hasattr(actor, "pelvis_feedback") or (representation is not None
                                             and getattr(representation, "_pelvis_feedback_goal", False)):
        raise ValueError("Pelvis feedback is already installed")
    if representation is not None:
        from supermimic.representations import GOAL_REL_ORI_DIM, GOAL_REL_POS_DIM, NUM_GOAL_FRAMES

        if (NUM_GOAL_FRAMES, GOAL_REL_POS_DIM, GOAL_REL_ORI_DIM) != (GOAL_FRAMES, 30, 60):
            raise ValueError("Pelvis feedback requires the official 10-frame motion layout")
        compute_goal = representation.compute_wm_goal
        start_pos = GOAL_FRAMES * 2 * JOINTS

    original_forward = actor.forward
    original_update = actor.update_normalization
    parameter = next(actor.parameters())
    with torch.random.fork_rng(devices=[]):
        feedback = PelvisPositionFeedback(max_action_delta=max_action_delta, position_scale=position_scale)
    actor.pelvis_feedback = feedback.to(parameter)

    def forward(obs_td):
        inputs, xyz = _actor_inputs(obs_td)
        return original_forward(inputs) + feedback(xyz)

    def update_normalization(obs_td):
        inputs, _ = _actor_inputs(obs_td)
        original_update(inputs)

    actor.forward = forward
    actor.update_normalization = update_normalization

    if representation is not None:
        def compute_feedback_goal(motion, motion_times, aux_state):
            wm_goal, actor_goal = compute_goal(motion, motion_times, aux_state)
            xyz = wm_goal[..., start_pos:start_pos + POSITION_DIM]
            return wm_goal, motion_goal_with_pelvis_error(actor_goal, xyz)

        representation.compute_wm_goal = compute_feedback_goal
        representation._pelvis_feedback_goal = True
    return feedback
