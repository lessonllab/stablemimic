"""Two softly blended experts and PPO with training-only routing losses."""

from __future__ import annotations

import copy
import json
from math import cos, isfinite, radians
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import GaussianDistribution
from torch import nn
from torch.nn import functional as F

from stablemimic.task import ACTOR_FRAME, GATE_FRAME, HISTORY, POLICY_JOINTS


ACTOR_SIZE = ACTOR_FRAME * HISTORY
GATE_SIZE = GATE_FRAME * HISTORY
JOINT_COUNT = len(POLICY_JOINTS)
TORSO_TRANSLATION = slice(2 * JOINT_COUNT, 2 * JOINT_COUNT + 3)
# Torso orientation and the two pelvis velocities precede projected gravity.
PELVIS_GRAVITY = slice(TORSO_TRANSLATION.stop + 12, TORSO_TRANSLATION.stop + 15)
# The G1 nominal waist angles are zero, so the observed offsets are the joint angles.
WAIST_ANGLES = tuple(PELVIS_GRAVITY.stop + POLICY_JOINTS.index(f"waist_{joint}_joint")
                     for joint in ("yaw", "roll", "pitch"))
ARM_JOINTS = tuple(sorted(
    POLICY_JOINTS.index(f"{side}_{joint}_joint")
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                  "wrist_roll", "wrist_pitch", "wrist_yaw")
))
ARM_VELOCITIES = tuple(index + JOINT_COUNT for index in ARM_JOINTS)
ARM_MASK = tuple(index in ARM_JOINTS for index in range(JOINT_COUNT))
UPRIGHT_TILT_COS = cos(radians(28))
FALLEN_TILT_COS = cos(radians(60))


def torso_world_up(pelvis_gravity: torch.Tensor, waist_angles: torch.Tensor) -> torch.Tensor:
    """Rotate world up from pelvis coordinates through the G1 yaw, roll, pitch chain."""
    yaw, roll, pitch = waist_angles.unbind(-1)
    cy, sy = yaw.cos(), yaw.sin()
    cr, sr = roll.cos(), roll.sin()
    cp, sp = pitch.cos(), pitch.sin()
    x, y, z = (-pelvis_gravity).unbind(-1)
    yaw_x, yaw_y = cy * x + sy * y, -sy * x + cy * y
    roll_y, roll_z = cr * yaw_y + sr * z, -sr * yaw_y + cr * z
    return torch.stack((cp * yaw_x - sp * roll_z, roll_y, sp * yaw_x + cp * roll_z), dim=-1)


def recovery_translation_delta(frames: torch.Tensor, radius: float) -> torch.Tensor:
    """Return the per-frame change to torso translation in the recovery input."""
    translation = frames[..., TORSO_TRANSLATION]
    waist_angles = torch.stack(tuple(frames[..., index] for index in WAIST_ANGLES), dim=-1)
    up = torso_world_up(frames[..., PELVIS_GRAVITY], waist_angles)
    length = torch.linalg.vector_norm(up, dim=-1, keepdim=True)
    up = up / length.clamp_min(1e-6)
    horizontal = translation - (translation * up).sum(dim=-1, keepdim=True) * up
    horizontal_length = torch.linalg.vector_norm(horizontal, dim=-1, keepdim=True)
    scale = radius / horizontal_length.clamp_min(radius)
    return torch.where(length > 1e-6, (scale - 1) * horizontal, 0.0)


def _neutralize_arm_commands(frames: torch.Tensor, nominal_joints: torch.Tensor) -> torch.Tensor:
    # Projected gravity already gives the cosine of pelvis tilt in the observed frame.
    up = -frames[..., PELVIS_GRAVITY][..., 2:3]
    fraction = ((UPRIGHT_TILT_COS - up) / (UPRIGHT_TILT_COS - FALLEN_TILT_COS)).clamp(0, 1)
    weight = fraction.square() * (3 - 2 * fraction)
    arm = frames.new_tensor(ARM_MASK, dtype=torch.bool)
    position = frames[..., :JOINT_COUNT]
    velocity = frames[..., JOINT_COUNT:2 * JOINT_COUNT]
    position = torch.where(arm, torch.lerp(position, nominal_joints, weight), position)
    velocity = torch.where(arm, velocity * (1 - weight), velocity)
    return torch.cat((position, velocity, frames[..., 2 * JOINT_COUNT:]), dim=-1)


def _recovery_latent(latent: torch.Tensor, policy: torch.Tensor, normalizer: nn.Module,
                     radius: float | None, nominal_joints: torch.Tensor | None) -> torch.Tensor:
    if radius is None and nominal_joints is None:
        return latent
    frames = policy.unflatten(-1, (HISTORY, ACTOR_FRAME))
    denom = None if isinstance(normalizer, nn.Identity) else (
        normalizer._std[..., :ACTOR_SIZE].unflatten(-1, (HISTORY, ACTOR_FRAME)) + normalizer.eps
    )
    recovery = latent[..., :ACTOR_SIZE].unflatten(-1, (HISTORY, ACTOR_FRAME))
    if nominal_joints is not None:
        recovery = _neutralize_arm_commands(frames, nominal_joints)
        if denom is not None:
            mean = normalizer._mean[..., :ACTOR_SIZE].unflatten(-1, (HISTORY, ACTOR_FRAME))
            recovery = (recovery - mean) / denom
    if radius is not None:
        delta = recovery_translation_delta(frames, radius)
        if denom is not None:
            delta = delta / denom[..., TORSO_TRANSLATION]
        recovery = torch.cat((recovery[..., :TORSO_TRANSLATION.start],
                              recovery[..., TORSO_TRANSLATION] + delta,
                              recovery[..., TORSO_TRANSLATION.stop:]), dim=-1)
    return torch.cat((latent[..., :ACTOR_SIZE], recovery.flatten(-2), latent[..., -GATE_SIZE:]), dim=-1)


def _policy_ordered_joint_values(patterns, default):
    from mjlab.utils.lab_api.string import resolve_matching_names_values

    indices, _, values = resolve_matching_names_values(patterns, POLICY_JOINTS)
    ordered = [default] * JOINT_COUNT
    for index, value in zip(indices, values, strict=True):
        ordered[index] = value
    return ordered


class SharedGaussianDistribution(GaussianDistribution):
    """Broadcast one learned standard deviation over all action coordinates."""

    def __init__(self, output_dim: int, **kwargs):
        super().__init__(1, **kwargs)
        self.output_dim = output_dim

    def _load_from_state_dict(self, state_dict, prefix, *args):
        name = "std_param" if self.std_type == "scalar" else "log_std_param"
        key = prefix + name
        legacy = state_dict.get(key)
        if legacy is not None and self.output_dim > 1 and legacy.shape == (self.output_dim,):
            state_dict[key] = legacy.mean().reshape(1)
        super()._load_from_state_dict(state_dict, prefix, *args)


class Mixture(nn.Module):
    def __init__(self, output_dim: int, hidden_dims: tuple[int, ...], activation: str,
                 gate_temperature: float = 1.0):
        super().__init__()
        if gate_temperature <= 0 or not isfinite(gate_temperature):
            raise ValueError("门控温度 tau 必须为有限正数")
        self.gate_temperature = float(gate_temperature)
        self.experts = nn.ModuleList(MLP(ACTOR_SIZE, output_dim, hidden_dims, activation) for _ in range(2))
        # 128,64 gives the paper's published actor parameter count with the shared std.
        self.gate = MLP(GATE_SIZE, 2, (128, 64), activation)
        for expert in self.experts:
            nn.init.orthogonal_(expert[-1].weight, gain=0.01)
            nn.init.zeros_(expert[-1].bias)

    def components(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nominal = self.experts[0](latent[..., :ACTOR_SIZE]).float()
        # The optional recovery input sits next to the gate. Otherwise both experts read the policy.
        recovery = self.experts[1](latent[..., -(ACTOR_SIZE + GATE_SIZE):-GATE_SIZE]).float()
        return nominal, recovery, self.gate(latent[..., -GATE_SIZE:]).float()

    def blend(self, nominal: torch.Tensor, recovery: torch.Tensor, logits: torch.Tensor):
        weights = torch.softmax(logits / self.gate_temperature, dim=-1)
        return nominal * weights[..., :1] + recovery * weights[..., 1:], weights

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.blend(*self.components(latent))[0]


class SingleMLPBackbone(nn.Module):
    """论文表 III/IV/V 中的 Single-MLP 消融主干（1024-512-256，共享观测与动作接口）。"""

    def __init__(self, output_dim: int, hidden_dims: tuple[int, ...] = (1024, 512, 256), activation: str = "elu"):
        super().__init__()
        self.net = MLP(ACTOR_SIZE, output_dim, hidden_dims, activation)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net(latent[..., :ACTOR_SIZE]).float()


class GatedActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims, activation="elu",
                 distribution_cfg=None, gate_temperature: float = 1.0, **kwargs):
        if distribution_cfg is not None:
            distribution_cfg = {**distribution_cfg, "class_name": SharedGaussianDistribution}
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,), activation=activation,
                         distribution_cfg=distribution_cfg, **kwargs)
        if list(self.obs_groups) != ["actor", "gate"] or self.obs_dim != ACTOR_SIZE + GATE_SIZE:
            raise ValueError("StableMimic expects a four-frame actor and gate history")
        self.mlp = Mixture(output_dim, hidden_dims, activation, gate_temperature=gate_temperature)
        self.freeze_normalizer = False
        self.recovery_command_radius: float | None = None
        self.register_buffer("_recovery_nominal_joint_positions", None, persistent=False)

    @property
    def neutral_recovery_arms(self) -> bool:
        return self._recovery_nominal_joint_positions is not None

    def set_neutral_recovery_arms(self, enabled: bool, *, nominal_joint_positions=None) -> None:
        if not enabled:
            self._recovery_nominal_joint_positions = None
            return
        if nominal_joint_positions is None:
            from mjlab.asset_zoo.robots import get_g1_robot_cfg

            nominal_joint_positions = _policy_ordered_joint_values(get_g1_robot_cfg().init_state.joint_pos, 0.0)
        parameter = next(self.parameters())
        nominal = torch.as_tensor(nominal_joint_positions, device=parameter.device, dtype=parameter.dtype)
        if nominal.shape != (JOINT_COUNT,) or not torch.isfinite(nominal).all():
            raise ValueError("Neutral recovery arms require 29 finite nominal joint positions")
        self._recovery_nominal_joint_positions = nominal.detach().clone()

    def set_recovery_command_radius(self, radius: float | None) -> None:
        if radius is not None and (not isfinite(radius) or radius <= 0):
            raise ValueError("Recovery command radius must be finite and positive")
        self.recovery_command_radius = radius

    def get_latent(self, obs, masks=None, hidden_state=None):
        latent = super().get_latent(obs, masks, hidden_state)
        return _recovery_latent(latent, obs["actor"], self.obs_normalizer, self.recovery_command_radius,
                                self._recovery_nominal_joint_positions)

    def routing(self, obs):
        return self.mlp.blend(*self.mlp.components(self.get_latent(obs)))

    def update_normalization(self, obs):
        if not self.freeze_normalizer:
            super().update_normalization(obs)

    def preceding_logits(self, gate: torch.Tensor) -> torch.Tensor:
        normalizer = self.obs_normalizer
        value = (gate - normalizer._mean[..., ACTOR_SIZE:]) / (normalizer._std[..., ACTOR_SIZE:] + normalizer.eps)
        return self.mlp.gate(value).float()


class SingleMLPActor(MLPModel):
    """论文 III-D 的加宽单主干消融策略（1024-512-256），共享观测归一化与部署接口。"""

    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(1024, 512, 256), activation="elu",
                 distribution_cfg=None, **kwargs):
        if distribution_cfg is not None:
            distribution_cfg = {**distribution_cfg, "class_name": SharedGaussianDistribution}
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=(1,), activation=activation,
                         distribution_cfg=distribution_cfg, **kwargs)
        if list(self.obs_groups) != ["actor", "gate"] or self.obs_dim != ACTOR_SIZE + GATE_SIZE:
            raise ValueError("StableMimic expects a four-frame actor and gate history")
        self.mlp = SingleMLPBackbone(output_dim, tuple(hidden_dims), activation)
        self.freeze_normalizer = False
        self.recovery_command_radius: float | None = None
        self.register_buffer("_recovery_nominal_joint_positions", None, persistent=False)

    @property
    def neutral_recovery_arms(self) -> bool:
        return False

    def set_neutral_recovery_arms(self, enabled: bool, *, nominal_joint_positions=None) -> None:
        if enabled:
            raise ValueError("Single-MLP 消融策略不支持恢复专家上肢中立化")

    def set_recovery_command_radius(self, radius: float | None) -> None:
        if radius is not None:
            raise ValueError("Single-MLP 消融策略不支持恢复专家水平半径限幅")

    def routing(self, obs):
        mean = self.mlp(self.get_latent(obs))
        weights = mean.new_zeros((*mean.shape[:-1], 2))
        weights[..., 0] = 1.0
        return mean, weights

    def update_normalization(self, obs):
        if not self.freeze_normalizer:
            super().update_normalization(obs)


class StablePPO(PPO):
    """Feed-forward PPO using RSL-RL collection, GAE, storage, and checkpointing."""

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        restored = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            parameter = next(self._raw_actor.distribution.parameters())
            state = self.optimizer.state.get(parameter, {})
            if any(torch.is_tensor(value) and value.ndim and value.shape != parameter.shape
                   for value in state.values()):
                # The old per-joint moments cannot be assigned to a scalar parameter.
                self.optimizer.state.pop(parameter)
        return restored

    def update(self) -> dict[str, float]:
        storage = self.storage
        observations = storage.observations
        is_moe = isinstance(self._raw_actor, GatedActor)
        if is_moe:
            labels = observations["routing"]
            preceding = torch.cat((observations["gate"][:1], observations["gate"][:-1]), dim=0)
            continuity = torch.zeros_like(labels[..., :1])
            same_label = (labels[1:] == labels[:-1]).all(dim=-1, keepdim=True)
            hard_label = labels[1:].amax(dim=-1, keepdim=True) >= 0.999
            continuity[1:] = same_label & hard_label & ~storage.dones[:-1].bool()
            observations.set("preceding_gate", preceding)
            observations.set("same_phase", continuity)
        averages = torch.zeros(7, device=self.device)
        updates = self.num_mini_batches * self.num_learning_epochs
        max_lr = getattr(self, "max_learning_rate", 1e-2)
        try:
            for batch in storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
                with torch.amp.autocast(device_type=torch.device(self.device).type,
                                        enabled=self.use_mixed_precision, dtype=torch.bfloat16):
                    actor = self.actor
                    latent = actor.get_latent(batch.observations)
                    if is_moe:
                        nominal, recovery, logits = actor.mlp.components(latent)
                        mean, weights = actor.mlp.blend(nominal, recovery, logits)
                    else:
                        mean = actor.mlp(latent)
                    actor.distribution.update(mean)
                    log_probability = actor.get_output_log_prob(batch.actions)
                    entropy = actor.output_entropy.mean()
                    values = self.critic(batch.observations).float()

                    ratio = (log_probability - batch.old_actions_log_prob.squeeze(-1)).exp()
                    advantage = batch.advantages.squeeze(-1)
                    loss_policy = -torch.minimum(ratio * advantage,
                                                 ratio.clamp(1 - self.clip_param, 1 + self.clip_param) * advantage).mean()
                    clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    loss_value = torch.maximum((values - batch.returns).square(), (clipped - batch.returns).square()).mean()
                    loss = loss_policy + loss_value - self.entropy_coef * entropy
                    if is_moe:
                        target = batch.observations["routing"]
                        soft = (target.amax(-1) < 0.999).float()
                        ce = -(target * F.log_softmax(logits / actor.mlp.gate_temperature, dim=-1)).sum(-1)
                        loss_gate = ((1 + 3 * soft) * ce).mean()
                        previous = (actor.preceding_logits(batch.observations["preceding_gate"])
                                    / actor.mlp.gate_temperature).softmax(-1)
                        mask = batch.observations["same_phase"].squeeze(-1)
                        consistency = ((weights - previous).square().mean(-1) * mask).sum() / mask.sum().clamp_min(1)
                        alignment = ((nominal - recovery).square().mean(-1) * soft).sum() / soft.sum().clamp_min(1)
                        loss = loss + 0.1 * loss_gate + 0.01 * consistency + 0.01 * alignment
                    else:
                        zero = loss_policy.new_zeros(())
                        loss_gate = consistency = alignment = zero

                with torch.no_grad():
                    divergence = actor.get_kl_divergence(batch.old_distribution_params, actor.output_distribution_params).mean()
                    kl = divergence.item()
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError("Nonfinite StableMimic PPO loss")
                    if self.schedule == "adaptive":
                        if kl > 2 * self.desired_kl:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif 0 < kl < 0.5 * self.desired_kl:
                            self.learning_rate = min(max_lr, self.learning_rate * 1.5)
                        self.optimizer.param_groups[0]["lr"] = self.learning_rate
                    averages += torch.stack((loss_policy, loss_value, entropy / batch.actions.shape[-1], loss_gate,
                                             consistency, alignment, divergence)).detach()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
        finally:
            if is_moe:
                observations.del_("preceding_gate")
                observations.del_("same_phase")

        flat = observations.flatten(0, 1)
        self.actor.update_normalization(flat)
        self.critic.update_normalization(flat)
        storage.clear()
        result = dict(zip(("surrogate", "value", "entropy", "gate_ce", "consistency", "alignment", "kl"),
                          (averages / updates).tolist(), strict=True))
        result["policy_std"] = float(self._raw_actor.distribution.std_param.detach().mean().item()
                                     if self._raw_actor.distribution.std_type == "scalar"
                                     else self._raw_actor.distribution.log_std_param.detach().exp().mean().item())
        return result


class DeploymentActor(nn.Module):
    """Export only normalized proprioception, live command and the two expert means (or Single-MLP)."""

    def __init__(self, actor: GatedActor | SingleMLPActor):
        super().__init__()
        self.is_moe = isinstance(actor, GatedActor)
        self.normalizer = copy.deepcopy(actor.obs_normalizer)
        self.mixture = copy.deepcopy(actor.mlp)
        self.recovery_command_radius = actor.recovery_command_radius
        self.register_buffer("_recovery_nominal_joint_positions",
                             copy.deepcopy(actor._recovery_nominal_joint_positions), persistent=False)

    def forward(self, policy: torch.Tensor, gate: torch.Tensor):
        latent = self.normalizer(torch.cat((policy, gate), dim=-1))
        if not self.is_moe:
            action = self.mixture(latent)
            weights = action.new_zeros((action.shape[0], 2))
            weights[:, 0] = 1.0
            return action, weights
        latent = _recovery_latent(latent, policy, self.normalizer, self.recovery_command_radius,
                                  self._recovery_nominal_joint_positions)
        return self.mixture.blend(*self.mixture.components(latent))


def deployment_metadata() -> dict:
    """Read the G1 joint and PD settings needed by the MuJoCo deployment."""
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1
    from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

    from stablemimic.task import ACTION_CLIP

    cfg = unitree_g1_flat_tracking_env_cfg()
    robot = cfg.scene.entities["robot"]
    model = robot.build().compile()
    joint_ids = [model.joint(name).id for name in POLICY_JOINTS]
    dof_ids = model.jnt_dofadr[joint_ids]
    actuator_for_joint = {joint: index for index, joint in enumerate(model.actuator_trnid[:, 0])}
    actuators = [actuator_for_joint[joint] for joint in joint_ids]

    velocity_limits = {}
    for actuator, motor in (
        (g1.G1_ACTUATOR_5020, g1.ACTUATOR_5020),
        (g1.G1_ACTUATOR_7520_14, g1.ACTUATOR_7520_14),
        (g1.G1_ACTUATOR_7520_22, g1.ACTUATOR_7520_22),
        (g1.G1_ACTUATOR_4010, g1.ACTUATOR_4010),
        (g1.G1_ACTUATOR_WAIST, g1.ACTUATOR_5020),
        (g1.G1_ACTUATOR_ANKLE, g1.ACTUATOR_5020),
    ):
        velocity_limits.update(dict.fromkeys(actuator.target_names_expr, motor.velocity_limit))

    return {
        "joint_names": list(POLICY_JOINTS),
        "nominal_joint_positions": _policy_ordered_joint_values(robot.init_state.joint_pos, 0.0),
        "action_scale": _policy_ordered_joint_values(cfg.actions["joint_pos"].scale, 1.0),
        "action_clip": ACTION_CLIP,
        "drive": {
            "stiffness": model.actuator_gainprm[actuators, 0].tolist(),
            "damping": (-model.actuator_biasprm[actuators, 2]).tolist(),
            "armature": model.dof_armature[dof_ids].tolist(),
            "joint_effort_limit": model.actuator_forcerange[actuators, 1].tolist(),
            "joint_velocity_limit": _policy_ordered_joint_values(velocity_limits, 0.0),
        },
    }


@torch.no_grad()
def initialize_from_onnx(actor: GatedActor, path: Path) -> dict:
    """Read the public 34500 graph or a graph produced by this project's exporter."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    drive = json.loads(metadata["stablemimic.mujoco.v1"])
    if tuple(drive["joint_names"]) != POLICY_JOINTS:
        raise ValueError("The ONNX joint order differs from this task")
    local = "stablemimic.mjlab.v1" in metadata
    if local:
        drive["training"] = json.loads(metadata["stablemimic.mjlab.v1"])
        if drive["training"].get("architecture") == "causal_gencoord_nominal":
            raise ValueError("Use --onnx-runtime to run the exported native tracking decoder")
    data = {item.name: torch.from_numpy(numpy_helper.to_array(item).copy()) for item in model.graph.initializer}
    for name, parameter in actor.mlp.named_parameters():
        prefix = "mixture" if local else "actor"
        parameter.copy_(data[f"{prefix}.{name}"])
    norm = actor.obs_normalizer
    mean_names = ("normalizer._mean",) if local else ("actor.obs_normalizer._mean", "actor.gate_normalizer._mean")
    means = torch.cat([data[name] for name in mean_names], dim=-1)
    scales = []
    for name in mean_names:
        centered = {node.output[0] for node in model.graph.node if node.op_type == "Sub" and node.input[1] == name}
        denominators = {node.input[1] for node in model.graph.node
                        if node.op_type == "Div" and node.input[0] in centered and node.input[1] in data}
        if len(denominators) != 1:
            raise ValueError(f"Unexpected ONNX normalization for {name}")
        scales.append(data[denominators.pop()])
    denominator = torch.cat(scales, dim=-1)
    if denominator.shape != means.shape or denominator.min() <= 0:
        raise ValueError("Unexpected ONNX normalization tensors")
    norm.eps = float(denominator.min())
    norm._mean.copy_(means)
    norm._std.copy_(denominator - norm.eps)
    norm._var.copy_(norm._std.square())
    actor.freeze_normalizer = True
    return drive
