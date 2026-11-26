"""StableMimic policy observations for differentiable tracking rollouts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, quat_conjugate, quat_mul

from stablemimic.task import ACTION_CLIP, HISTORY, POLICY_JOINTS, reference

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from stablemimic.policy import GatedActor


JOINTS = len(POLICY_JOINTS)
FULL_STATE_FIELDS = (3, 4, JOINTS, 3, 3, JOINTS)


def motion_state_to_full_state(state: torch.Tensor) -> torch.Tensor:
    """Convert a MotionBank frame into the physics replay's GenCoord layout."""
    position, quat, linear, angular, joints, joint_vel = state.split((3, 4, 3, 3, JOINTS, JOINTS), dim=-1)
    return torch.cat((position, quat, joints, linear, angular, joint_vel), dim=-1)


class ImaginedActorObservation:
    """Construct the nominal, noise-free policy frames on the environment's device."""

    def __init__(self, torso_fk: ForwardKinematics, to_policy: torch.Tensor, nominal_joints: torch.Tensor,
                 pelvis_com_offset: torch.Tensor, gravity_w: torch.Tensor):
        self.torso_fk = torso_fk
        self.to_policy = to_policy
        self.nominal_joints = nominal_joints
        self.pelvis_com_offset = pelvis_com_offset
        self.gravity_w = gravity_w

    @classmethod
    def from_env(cls, env: ManagerBasedRlEnv) -> Self:
        task = reference(env)
        robot = task.robot
        model = env.sim.mj_model
        policy_order = task.to_policy.detach().clone()
        nominal = robot.data.default_joint_pos[0].index_select(-1, policy_order).detach().clone()
        torso_fk = ForwardKinematics(model, robot.indexing.body_ids, robot.indexing.joint_q_adr,
                                     task.body_rows[task.torso:task.torso + 1],
                                     device=str(env.device), dtype=nominal.dtype)
        pelvis_com = nominal.new_tensor(model.body_ipos[int(robot.indexing.root_body_id)])
        gravity_w = robot.data.gravity_vec_w[0].detach().clone()
        return cls(torso_fk, policy_order, nominal, pelvis_com, gravity_w)

    def torso_pose(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return torso link position and wxyz rotation from a GenCoord full state."""
        pos, quat, _, _ = self.torso_fk(*state.split(FULL_STATE_FIELDS, dim=-1))
        return pos.squeeze(-2), quat.squeeze(-2)

    def next_frame(self, state: torch.Tensor, previous_policy_action: torch.Tensor, target_state: torch.Tensor,
                   *, target_torso: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        """Build both observation frames for the same physics and command time index.

        Full states use [root position, root quaternion, joint positions, root link
        linear velocity, root link angular velocity, joint velocities]. Root
        positions share the environment-local origin and use world axes, twists
        use world axes, and joints use mjlab order. Target XY includes the motion
        alignment. Supply the StableMimic-order action applied to enter this state.
        """
        _, root_quat, joint_pos, root_lin, root_ang, joint_vel = state.split(FULL_STATE_FIELDS, dim=-1)
        _, _, target_joints, _, _, target_joint_vel = target_state.split(FULL_STATE_FIELDS, dim=-1)
        torso_pos, torso_quat = self.torso_pose(state)
        target_pos, target_quat = self.torso_pose(target_state) if target_torso is None else target_torso
        translation = quat_apply_inverse(torso_quat, target_pos - torso_pos)
        rotation = matrix_from_quat(quat_mul(quat_conjugate(torso_quat), target_quat))[..., :2].flatten(-2)

        angular = quat_apply_inverse(root_quat, root_ang)
        # The simulator's linear observation is at the pelvis COM. State stores
        # velocity at the link origin, so shift the point in pelvis coordinates.
        linear = quat_apply_inverse(root_quat, root_lin)
        linear = linear + torch.cross(angular, self.pelvis_com_offset.expand_as(angular), dim=-1)
        gravity = quat_apply_inverse(root_quat, self.gravity_w.expand_as(angular))
        position = joint_pos.index_select(-1, self.to_policy) - self.nominal_joints
        velocity = joint_vel.index_select(-1, self.to_policy)
        last_action = previous_policy_action.clamp(-ACTION_CLIP, ACTION_CLIP)
        gate = torch.cat((angular, gravity, position, velocity, last_action), dim=-1)

        command_joints = target_joints.index_select(-1, self.to_policy)
        command_vel = target_joint_vel.index_select(-1, self.to_policy)
        masked_recovery = command_joints.new_zeros((*command_joints.shape[:-1], 2 * JOINTS))
        actor = torch.cat((command_joints, command_vel, translation, rotation, linear, gate, masked_recovery), dim=-1)
        return {"actor": actor, "gate": gate}


def reset_history(frame: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Initialize a flattened four-frame history with the first observation."""
    return {name: torch.cat((value,) * HISTORY, dim=-1) for name, value in frame.items()}


def append_history(history: dict[str, torch.Tensor], frame: dict[str, torch.Tensor],
                   *, reset: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Append newest last and optionally backfill episodes that just reset."""
    updated = {name: torch.cat((history[name][..., value.shape[-1]:], value), dim=-1)
               for name, value in frame.items()}
    if reset is not None:
        updated = {name: torch.where(reset[..., None], value, updated[name])
                   for name, value in reset_history(frame).items()}
    return updated


def freeze_for_tracking(actor: GatedActor) -> tuple[torch.nn.Parameter, ...]:
    """Return the nominal expert's trainable parameters and freeze running statistics."""
    actor.requires_grad_(False)
    actor.freeze_normalizer = True
    tracking = actor.mlp.experts[0]
    tracking.requires_grad_(True)
    return tuple(tracking.parameters())
