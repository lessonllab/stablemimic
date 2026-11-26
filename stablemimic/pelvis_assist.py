"""Training-only pelvis forces and outcome-based strength reduction."""

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_conjugate, quat_mul, yaw_quat

from stablemimic.motions import FPS


PROBE_FRACTION = 0.20
RELEASE_TICKS = round(0.72 * FPS)
SETTLE_TICKS = round(0.50 * FPS)


class PelvisAssist:
    def __init__(self, num_envs: int, mass: float, gravity: float, device: str):
        self.mass = mass
        self.weight = mass * gravity
        self.strength = 1.0
        self._generation = 0
        self._attempt_generation = torch.zeros(num_envs, device=device, dtype=torch.long)
        self._attempt_strength = torch.zeros(num_envs, device=device)
        self._pending = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.probe = torch.zeros_like(self._pending)
        self.applied = torch.zeros_like(self._pending)
        self._standing_ticks = torch.zeros_like(self._attempt_generation)
        self._heading = torch.zeros((num_envs, 4), device=device)
        self._heading[:, 0] = 1.0
        # Rows distinguish the aided and probe cohorts. Columns are attempts and successes.
        self._window = torch.zeros((2, 2), device=device, dtype=torch.long)
        self._totals = torch.zeros_like(self._window)

    def begin(self, ids: torch.Tensor, eligible: torch.Tensor, robot_quat: torch.Tensor,
              ref_quat: torch.Tensor) -> None:
        self._pending[ids] = eligible
        probe = torch.rand(len(ids), device=ids.device) < PROBE_FRACTION
        self.probe[ids] = eligible & probe
        self._attempt_strength[ids] = torch.where(eligible & ~probe, self.strength, 0.0)
        self._attempt_generation[ids] = self._generation
        self._standing_ticks[ids] = 0
        self.applied[ids] = False
        self._heading[ids] = yaw_quat(quat_mul(robot_quat, quat_conjugate(ref_quat)))

    def wrench(self, recovering: torch.Tensor, ticks_to_end: torch.Tensor, height: torch.Tensor,
               robot_quat: torch.Tensor, linear_velocity: torch.Tensor, angular_velocity: torch.Tensor,
               next_reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        remaining = (ticks_to_end / RELEASE_TICKS).clamp(0.0, 1.0)
        fade = remaining.square() * (3.0 - 2.0 * remaining)
        scale = (self._attempt_strength * fade) * (recovering & self._pending)

        desired_height = next_reference[:, 2]
        height_error = desired_height - height
        vertical_error = next_reference[:, 9] - linear_velocity[:, 2]
        weight_support = self.weight * ((desired_height - 0.20) / 0.40).clamp(0.0, 1.0)
        vertical_force = (weight_support + self.mass * (64.0 * height_error + 14.0 * vertical_error))
        vertical_force = scale * vertical_force.clamp(0.0, 1.6 * self.weight)

        desired_quat = quat_mul(self._heading, next_reference[:, 3:7])
        error = quat_mul(desired_quat, quat_conjugate(robot_quat))
        error = torch.where(error[:, :1] < 0.0, -error, error)
        rotation = error[:, 1:]
        length = torch.linalg.vector_norm(rotation, dim=-1, keepdim=True)
        rotation = rotation * (2.0 * torch.atan2(length, error[:, :1]) / length.clamp_min(1e-6))
        desired_angular = quat_apply(self._heading, next_reference[:, 10:13])
        tilt_error = (desired_angular - angular_velocity)[:, :2]
        tilt_torque = self.mass * (3.0 * rotation[:, :2] + 0.55 * tilt_error)
        magnitude = torch.linalg.vector_norm(tilt_torque, dim=-1, keepdim=True)
        limit = 0.20 * self.weight
        tilt_torque *= scale[:, None] * (limit / magnitude.clamp_min(limit))

        zeros = torch.zeros_like(vertical_force)
        force = torch.stack((zeros, zeros, vertical_force), dim=-1)
        torque = torch.cat((tilt_torque, zeros[:, None]), dim=-1)
        self.applied.copy_((vertical_force > 0.0) | (tilt_torque != 0.0).any(-1))
        return force, torque

    def observe(self, upright: torch.Tensor, interrupted: torch.Tensor) -> None:
        valid = self._pending & upright & ~self.applied
        self._standing_ticks = torch.where(valid, self._standing_ticks + 1, 0)
        success = self._pending & (self._standing_ticks >= SETTLE_TICKS) & ~interrupted
        finished = self._pending & (success | interrupted)
        assisted = finished & ~self.probe
        unaided = finished & self.probe
        self._totals += torch.stack((
            torch.stack((assisted.sum(), (assisted & success).sum())),
            torch.stack((unaided.sum(), (unaided & success).sum())),
        ))
        # Previous strengths can finish in later batches. Only current attempts may trigger a further reduction.
        current = self._attempt_generation == self._generation
        assisted &= current
        unaided &= current
        self._window += torch.stack((
            torch.stack((assisted.sum(), (assisted & success).sum())),
            torch.stack((unaided.sum(), (unaided & success).sum())),
        ))
        self._pending &= ~finished

    def advance(self) -> dict[str, float | int | None]:
        windows, totals = torch.stack((self._window, self._totals)).tolist()
        (aided_count, aided_success), (probe_count, probe_success) = windows
        next_strength = self.strength
        if aided_count >= 64:
            if aided_success >= 0.70 * aided_count:
                floor = 0.0 if probe_count >= 16 and probe_success >= 0.70 * probe_count else 0.20
                next_strength = min(self.strength, max(floor, round(self.strength - 0.10, 6)))
            self._window[0].zero_()
        if next_strength < self.strength:
            self.strength = next_strength
            self._generation += 1
            self._window.zero_()
        elif probe_count >= 64:
            self._window[1].zero_()

        (total_aided, total_aided_success), (total_probe, total_probe_success) = totals
        return {
            "pelvis_assist_strength": self.strength,
            "pelvis_assist_aided_attempts": total_aided,
            "pelvis_assist_aided_successes": total_aided_success,
            "pelvis_assist_probe_attempts": total_probe,
            "pelvis_assist_probe_successes": total_probe_success,
            "pelvis_assist_aided_window_rate": aided_success / aided_count if aided_count else None,
            "pelvis_assist_probe_window_rate": probe_success / probe_count if probe_count else None,
        }

    def state_dict(self) -> dict:
        return {"version": 1, "strength": self.strength, "generation": self._generation,
                "totals": self._totals.detach().cpu().clone(), "window": self._window.detach().cpu().clone()}

    def load_state_dict(self, state: dict) -> None:
        strength, generation = state["strength"], state["generation"]
        if state.get("version") != 1 or not 0 <= strength <= 1 or not isinstance(generation, int) or generation < 0:
            raise ValueError("Invalid pelvis assistance checkpoint")
        tensors = [state[key] for key in ("totals", "window")]
        if any(value.shape != (2, 2) or value.dtype != torch.long or (value < 0).any()
               or (value[:, 1] > value[:, 0]).any() for value in tensors):
            raise ValueError("Invalid pelvis assistance outcomes")
        self.strength, self._generation = strength, generation
        self._totals.copy_(tensors[0])
        self._window.copy_(tensors[1])
        self._pending.zero_()
