"""Ablate access to future reference frames while keeping the native actor fixed."""

from __future__ import annotations

from typing import Literal

import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_from_angle_axis, quat_inv, quat_mul

from stablemimic.native_teacher import JOINTS, NativeTeacher
from stablemimic.task import HISTORY, reference


EXTRAPOLATION_SECONDS = 0.10
MAX_JOINT_DELTA = 0.35
MAX_JOINT_VELOCITY = 8.0
MAX_JOINT_ACCELERATION = 30.0
MAX_ROOT_ANGULAR_VELOCITY = 3.0


def repeat_current_goal(current_goal: torch.Tensor, *, num_frames: int = 10) -> torch.Tensor:
    """Convert current [q_ref, dq_ref, relative pelvis rot6d] to a native held goal."""
    joints, rotation = current_goal.split((2 * JOINTS, 6), dim=-1)
    return torch.cat((joints,) * num_frames + (rotation,) * num_frames, dim=-1)


def _extrapolate(references: torch.Tensor, observed: torch.Tensor, offsets: torch.Tensor, dt: float):
    """Extrapolate from observed [root rotation, q_ref, dq_ref] and hold the endpoint."""
    oldest, current = references[:, 0], references[:, -1]
    past_quat, _, past_dq = oldest.split((4, JOINTS, JOINTS), dim=-1)
    quat, q, dq = current.split((4, JOINTS, JOINTS), dim=-1)
    elapsed = (observed - 1).clamp_min(1)[:, None] * dt
    time = offsets.clamp_max(EXTRAPOLATION_SECONDS)
    tau = time[None, :, None]

    acc = ((dq - past_dq) / elapsed).clamp(-MAX_JOINT_ACCELERATION, MAX_JOINT_ACCELERATION)
    speed = dq.clamp(-MAX_JOINT_VELOCITY, MAX_JOINT_VELOCITY)
    delta = speed[:, None] * tau + 0.5 * acc[:, None] * tau.square()
    forecast_q = q[:, None] + delta.clamp(-MAX_JOINT_DELTA, MAX_JOINT_DELTA)
    forecast_dq = (speed[:, None] + acc[:, None] * tau).clamp(-MAX_JOINT_VELOCITY, MAX_JOINT_VELOCITY)
    moving = (offsets[None, :, None] <= EXTRAPOLATION_SECONDS) & (delta.abs() < MAX_JOINT_DELTA)
    forecast_dq = torch.where(moving, forecast_dq, 0.0)
    forecast_dq = torch.cat((dq[:, None], forecast_dq[:, 1:]), dim=1)

    rotation_since_oldest = axis_angle_from_quat(quat_mul(quat, quat_inv(past_quat)))
    omega = rotation_since_oldest / elapsed
    angle = omega.norm(dim=-1, keepdim=True).clamp_max(MAX_ROOT_ANGULAR_VELOCITY) * time[None]
    relative = quat_from_angle_axis(angle, omega[:, None].expand(-1, len(time), -1))
    forecast_quat = quat_mul(relative, quat[:, None].expand_as(relative))
    return forecast_q, forecast_dq, forecast_quat


class CausalTeacher:
    """Run the same native motion actor with full, held, or extrapolated goals.

    All modes retain the native actor's 68-channel state from true current
    physics. The causal modes only query the current reference frame.
    """

    def __init__(self, teacher: NativeTeacher, *, mode: Literal["full", "repeat", "history"] = "repeat"):
        from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES

        if mode not in ("full", "repeat", "history"):
            raise ValueError(f"Unknown native teacher goal mode {mode!r}")
        self.teacher = teacher
        self.mode = mode
        self._env = teacher._env
        self._task = reference(self._env)
        self._offsets = torch.arange(NUM_GOAL_FRAMES, device=self._env.device) * (
            GOAL_FRAME_STRIDE * self._env.step_dt)
        self._history = None
        self._observed = None
        self._last_t = None
        self._last_step = None
        self.provenance = {**teacher.provenance, "goal_mode": mode, "true_current_state": True}
        if mode == "history":
            self.provenance["forecast"] = {
                "history": HISTORY, "duration_s": EXTRAPOLATION_SECONDS, "max_joint_delta_rad": MAX_JOINT_DELTA,
                "max_joint_velocity_rad_s": MAX_JOINT_VELOCITY, "max_joint_acceleration_rad_s2": MAX_JOINT_ACCELERATION,
                "max_root_angular_velocity_rad_s": MAX_ROOT_ANGULAR_VELOCITY, "hold_velocity": 0.0,
            }

    def _remember(self, current: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t, step = self._task.track_frame, self._env.episode_length_buf
        padded = current[:, None].expand(-1, HISTORY, -1)
        first = torch.ones_like(t)
        if self._history is None:
            history, observed = padded, first
        else:
            same = (step == self._last_step) & (t == self._last_t)
            next_step = (step == self._last_step + 1) & ((t == self._last_t + 1) | (t == self._last_t))
            updated = torch.cat((self._history[:, 1:], current[:, None]), dim=1)
            history = torch.where(same[:, None, None], self._history,
                                  torch.where(next_step[:, None, None], updated, padded))
            observed = torch.where(same, self._observed,
                                   torch.where(next_step, (self._observed + 1).clamp_max(HISTORY), first))
        self._history, self._observed = history, observed
        self._last_t, self._last_step = t.clone(), step.clone()
        return history, observed

    @torch.no_grad()
    def observations(self, env):
        """Return the teacher's raw native input TensorDict at the current state."""
        from supermimic.tasks.task_spec import build_actor_obs_td
        from supermimic.utils.helpers import quat_to_rot6d

        if env.unwrapped is not self._env:
            raise ValueError("Build the causal teacher for the supplied environment")
        if self.mode == "full":
            return self.teacher.observations(env)
        data = self._task.robot.data
        position = data.root_link_pos_w - self._env.scene.env_origins
        quat = data.root_link_quat_w
        full_state = torch.cat((position, quat, data.joint_pos, data.root_link_lin_vel_w,
                                data.root_link_ang_vel_w, data.joint_vel), dim=-1)
        state = self.teacher.representation.represent(full_state)
        current = self._task.tracking.states[self._task.track_frame]
        reference_quat, joint_targets = current[:, 3:7], current[:, 13:]
        inverse = quat_inv(quat)
        if self.mode == "repeat":
            rotation = quat_to_rot6d(quat_mul(inverse, reference_quat))
            goal = repeat_current_goal(torch.cat((joint_targets, rotation), dim=-1), num_frames=len(self._offsets))
        else:
            history, observed = self._remember(torch.cat((reference_quat, joint_targets), dim=-1))
            q, dq, forecast_quat = _extrapolate(history, observed, self._offsets, self._env.step_dt)
            relative = quat_mul(inverse[:, None].expand_as(forecast_quat), forecast_quat)
            rotation = quat_to_rot6d(relative)
            goal = torch.cat((torch.cat((q, dq), dim=-1).flatten(1), rotation.flatten(1)), dim=-1)
        return build_actor_obs_td({"motion": goal}, state[:, None])

    @torch.no_grad()
    def act(self, env) -> torch.Tensor:
        return self.teacher.actor(self.observations(env)).index_select(-1, self._task.to_policy)

    def routing(self, _obs) -> tuple[torch.Tensor, None]:
        return self.act(self._env), None
