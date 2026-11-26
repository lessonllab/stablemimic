"""Collect matched real tracking rollouts and supervise the frozen MoE's nominal expert."""

from __future__ import annotations

from typing import Protocol

import torch
from tensordict import TensorDict

from stablemimic.imagined_actor import freeze_for_tracking
from stablemimic.policy import ACTOR_SIZE, GATE_SIZE, GatedActor
from stablemimic.task import ACTION_CLIP, POLICY_JOINTS, TRACKING, falling, reference


JOINTS = len(POLICY_JOINTS)


class Teacher(Protocol):
    def act(self, env) -> torch.Tensor:
        """Read the current environment and return its raw StableMimic actions."""
        ...


def _fell(state: torch.Tensor) -> torch.Tensor:
    return falling(state[:, :3], 1 - 2 * state[:, 4:6].square().sum(-1))


class TrackingDAgger:
    """Capture teacher labels before stepping the same nominal StableMimic worlds.

    Construct with a student initialized from the comparison checkpoint. Each
    collection runs exactly steps*num_envs real control transitions. Teacher
    queries run on every state. A seed controls only the independent teacher
    action draws. Each call sets the intervention probability explicitly.
    """

    def __init__(self, env, student: GatedActor, teacher: Teacher, *, minimum_tracking_weight: float = 0.8):
        from mjlab.envs.mdp.actions import JointPositionAction

        self.env = env.unwrapped
        self.task = reference(self.env)
        if not (self.task.cfg.matched_tracking and self.env.cfg.auto_reset) or self.env.cfg.events:
            raise ValueError("DAgger requires the nominal matched tracking task with automatic episode resets")
        if not 0 <= minimum_tracking_weight <= 1:
            raise ValueError("minimum_tracking_weight must be between zero and one")
        drive = self.env.action_manager.get_term("joint_pos")
        robot = self.task.robot
        if (not isinstance(drive, JointPositionAction) or tuple(drive.target_names) != tuple(robot.joint_names)
                or drive.cfg.clip is not None or torch.count_nonzero(robot.data.encoder_bias)):
            raise ValueError("DAgger requires the matched affine G1 position drive and zero encoder bias")
        affine = []
        for value in (drive.scale, drive.offset):
            values = torch.as_tensor(value, device=self.env.device, dtype=torch.float32)
            rows = values.broadcast_to((self.env.num_envs, JOINTS))
            if not torch.equal(rows, rows[:1].expand_as(rows)):
                raise ValueError("DAgger requires one common PD action mapping")
            affine.append(rows[0, self.task.to_policy].clone())
        self.action_scale, self.action_offset = affine
        self.student = student
        self.teacher = teacher
        self.minimum_tracking_weight = minimum_tracking_weight
        self.tracking_parameters = freeze_for_tracking(student)
        self._started = False
        self._env_ids = torch.arange(self.env.num_envs, device=self.env.device)

    def joint_targets(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert raw StableMimic actions to commanded PD positions in policy order and radians."""
        return actions.clamp(-ACTION_CLIP, ACTION_CLIP) * self.action_scale + self.action_offset

    def _current_state(self) -> torch.Tensor:
        data = self.task.robot.data
        return torch.cat((data.root_link_pos_w - self.env.scene.env_origins, data.root_link_quat_w, data.joint_pos,
                          data.root_link_lin_vel_w, data.root_link_ang_vel_w, data.joint_vel), dim=-1)

    @torch.no_grad()
    def collect(self, *, steps: int, teacher_probability: float, seed: int,
                reset: bool = False, teacher_block: bool = False) -> tuple[TensorDict, dict[str, int | float]]:
        """Return time-major rows and actual collection accounting.

        The first call resets the environment. Later calls continue from the
        last observation unless reset is true. Auto-resets are accounted for in
        the returned trajectory. A valid row belongs to the nominal tracking
        region and has a finite teacher label. Only valid rows can use teacher
        actions. The state and all action labels belong to the pre-step sample.
        """
        if steps < 1 or not 0 <= teacher_probability <= 1:
            raise ValueError("Require positive steps and a teacher probability between zero and one")
        if not self._started or reset:
            observations, _ = self.env.reset()
            self._started = True
        else:
            observations = self.env.get_observations()
        rng = torch.Generator(device=self.env.device).manual_seed(seed)
        block_choice = (torch.rand(self.env.num_envs, device=self.env.device, generator=rng) < teacher_probability
                        if teacher_block else None)
        snapshots = []
        for _ in range(steps):
            obs = {key: observations[key].clone() for key in ("actor", "gate")}
            state = self._current_state()
            track_frame = self.task.track_frame.clone()
            episode_step = self.env.episode_length_buf.clone()
            goal = self.task.tracking.states[track_frame, :7]
            nominal = self.task.stage == TRACKING
            student, weights = self.student.routing(obs)
            if not torch.isfinite(student).all() or not torch.isfinite(weights).all():
                raise FloatingPointError("The student produced nonfinite tracking actions or weights")
            student = student.clamp(-ACTION_CLIP, ACTION_CLIP)
            teacher = self.teacher.act(self.env).to(student)
            if teacher.shape != student.shape:
                raise ValueError("The teacher must return actions[num_envs,29] in StableMimic policy order")
            teacher_finite = torch.isfinite(teacher).all(dim=-1)
            teacher = torch.where(teacher_finite[:, None], teacher.clamp(-ACTION_CLIP, ACTION_CLIP), 0)
            valid = (nominal & (weights[:, 0] >= self.minimum_tracking_weight)
                     & ~(_fell(state) & ~_fell(goal)) & teacher_finite)
            teacher_used = block_choice.clone() if block_choice is not None else (
                torch.rand(len(student), device=self.env.device, generator=rng) < teacher_probability)
            teacher_used &= valid
            applied = torch.where(teacher_used[:, None], teacher, student)
            observations, reward, terminated, truncated, _ = self.env.step(applied)
            snapshots.append(TensorDict(
                {**obs, "state": state, "track_frame": track_frame, "episode_step": episode_step,
                 "env_id": self._env_ids, "teacher_action": teacher, "teacher_joint_target": self.joint_targets(teacher),
                 "student_action": student, "applied_action": applied, "teacher_used": teacher_used, "valid": valid,
                 "teacher_finite": teacher_finite, "reward": reward.clone(), "terminated": terminated.clone(),
                 "truncated": truncated.clone()},
                batch_size=[self.env.num_envs],
            ))
        samples = torch.stack(snapshots, dim=0).flatten(0, 1)
        count = len(samples)
        metrics = {
            "physical_steps": count,
            "steps_per_env": steps,
            "mixture_seed": seed,
            "teacher_queries": count,
            "valid_samples": int(samples["valid"].sum()),
            "teacher_steps": int(samples["teacher_used"].sum()),
            "nonfinite_teacher_samples": count - int(samples["teacher_finite"].sum()),
            "terminated_episodes": int(samples["terminated"].sum()),
            "truncated_episodes": int(samples["truncated"].sum()),
            "teacher_probability": teacher_probability,
            "minimum_tracking_weight": self.minimum_tracking_weight,
            "mean_six_kernel": float(samples["reward"].mean()) / self.env.step_dt,
        }
        return samples, metrics

    def loss(self, samples: TensorDict, *, ankle_weight: float = 1.0) -> torch.Tensor:
        """Match teacher PD positions via the deployment blend, using only the two student inputs."""
        if len(samples.batch_size) != 1:
            raise ValueError("Expected a flattened DAgger batch")
        batch = samples[samples["valid"]]
        if not len(batch):
            raise ValueError("No valid nominal teacher labels in the batch")
        actor, gate, target = (batch[name] for name in ("actor", "gate", "teacher_joint_target"))
        if (actor.shape[-1] != ACTOR_SIZE or gate.shape[-1] != GATE_SIZE or target.shape[-1] != JOINTS):
            raise ValueError("Expected four-frame actor and gate inputs and a 29-joint teacher target")
        # Simulation collection is often called under inference mode. Create
        # normal tensors for the student backward pass in that case.
        actor, gate, target = tuple(value.clone() if torch.is_inference(value) else value
                                    for value in (actor, gate, target))
        obs = {"actor": actor.to(self.action_scale), "gate": gate.to(self.action_scale)}
        prediction, _ = self.student.routing(obs)
        error = (self.joint_targets(prediction) - target.to(prediction)).square()
        if ankle_weight == 1.0:
            return error.mean()
        if ankle_weight <= 0:
            raise ValueError("Ankle loss weight must be positive")
        weights = error.new_tensor([ankle_weight if "_ankle_" in name else 1.0 for name in POLICY_JOINTS])
        return (error * weights).sum(-1).mean() / weights.sum()

