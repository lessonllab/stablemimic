"""Reconstruct current native SuperMimic inputs from StableMimic observations."""

from __future__ import annotations

from typing import NamedTuple

import mujoco
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import matrix_from_quat
from torch import nn
from torch.nn import functional as F

from stablemimic.task import ACTOR_FRAME, GATE_FRAME, HISTORY, POLICY_JOINTS


JOINTS = len(POLICY_JOINTS)
TORSO_TRANSLATION = slice(2 * JOINTS, 2 * JOINTS + 3)
TORSO_ROTATION = slice(2 * JOINTS + 3, 2 * JOINTS + 9)
COM_VELOCITY = slice(TORSO_ROTATION.stop, TORSO_ROTATION.stop + 3)
FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")


class CausalInputs(NamedTuple):
    rep_state: torch.Tensor
    reference_joint_pos: torch.Tensor
    reference_joint_vel: torch.Tensor
    reference_root_rot6d: torch.Tensor

    @property
    def current_goal(self) -> torch.Tensor:
        """One current goal, in native joint order, with the pelvis-relative rotation last."""
        return torch.cat((self.reference_joint_pos, self.reference_joint_vel, self.reference_root_rot6d), dim=-1)


class _PelvisFrameFK(nn.Module, ForwardKinematics):
    """Reuse mjlab's exact FK and store its model constants as module buffers."""

    def __init__(self, model, body_ids, joint_addresses, rows, *, device, dtype):
        nn.Module.__init__(self)
        ForwardKinematics.__init__(self, model, body_ids, joint_addresses, rows, device=device, dtype=dtype)
        for name in ("consts", "col", "qpos0"):
            self.register_buffer(name, self.__dict__.pop(name))

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros_like(q[..., :3])
        identity = torch.cat((torch.ones_like(q[..., :1]), zero), dim=-1)
        pos, quat, _, _ = ForwardKinematics.__call__(self, zero, identity, q, zero, zero, torch.zeros_like(q))
        return pos, quat


def _current_frame(values: torch.Tensor, frame_width: int) -> torch.Tensor:
    if values.shape[-1] not in (frame_width, frame_width * HISTORY):
        raise ValueError(f"Expected {frame_width} or {frame_width * HISTORY} raw observation columns")
    return values[..., -frame_width:]


def _rotation_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    # Match the official interleaved first-two-column encoding and Gram–Schmidt inverse.
    first, second = rot6d.unflatten(-1, (3, 2)).unbind(-1)
    x = F.normalize(first, dim=-1)
    y = F.normalize(second - (x * second).sum(dim=-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.cross(x, y, dim=-1)), dim=-1)


class CausalState(nn.Module):
    """Decode [z, g_b, v_link_b, w_b, q_native, dq_native] and the current goal.

    Setup reads the fixed G1 model and nominal encoder offsets once. Forward uses
    only the provided deployment observations. Raw channels can be a single 221/93
    frame or a flattened 884/372 history ordered oldest to newest.
    """

    @torch.inference_mode(False)
    def __init__(self, model: mujoco.MjModel, *, body_ids: torch.Tensor, body_names: tuple[str, ...],
                 joint_addresses: torch.Tensor, joint_names: tuple[str, ...], nominal_joint_pos: torch.Tensor):
        super().__init__()
        if (len(joint_names) != JOINTS or set(joint_names) != set(POLICY_JOINTS)
                or nominal_joint_pos.shape != (JOINTS,)
                or body_names[0] != "pelvis" or "torso_link" not in body_names
                or any(name not in body_names for name in FOOT_LINKS)):
            raise ValueError("CausalState requires the native 29-DoF G1 articulation")

        body_ids, joint_addresses = body_ids.cpu(), joint_addresses.cpu()
        self.joint_names = joint_names
        device, dtype = nominal_joint_pos.device, nominal_joint_pos.dtype
        self.register_buffer("to_native", torch.tensor([POLICY_JOINTS.index(name) for name in joint_names], device=device))
        self.register_buffer("nominal_joint_pos", nominal_joint_pos.detach().clone())
        self.register_buffer("pelvis_com_b", torch.tensor(model.body_ipos[int(body_ids[0])], device=device, dtype=dtype))

        torso_row = torch.tensor([body_names.index("torso_link")])
        foot_rows = torch.tensor([body_names.index(name) for name in FOOT_LINKS])
        self.torso_fk = _PelvisFrameFK(model, body_ids, joint_addresses, torso_row, device=device, dtype=dtype)
        self.feet_fk = _PelvisFrameFK(model, body_ids, joint_addresses, foot_rows, device=device, dtype=dtype)

        geoms = []
        for i in range(model.ngeom):
            name = (model.geom(i).name or "").rsplit("/", 1)[-1]
            if name.startswith(("left_foot", "right_foot")) and name.endswith("_collision"):
                geoms.append(i)
        rows_by_body = {int(body_ids[row]): index for index, row in enumerate(foot_rows)}
        geom_bodies = model.geom_bodyid[geoms].tolist()
        if (set(geom_bodies) != set(rows_by_body)
                or not (model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_CAPSULE).all()):
            raise ValueError("CausalState requires the calibrated G1 foot collision capsules")
        self.register_buffer("capsule_body_rows", torch.tensor([rows_by_body[i] for i in geom_bodies], device=device))
        self.register_buffer("capsule_pos", torch.tensor(model.geom_pos[geoms], device=device, dtype=dtype))
        geom_quat = torch.tensor(model.geom_quat[geoms], device=device, dtype=dtype)
        self.register_buffer("capsule_axis", matrix_from_quat(geom_quat)[..., 2])
        self.register_buffer("capsule_size", torch.tensor(model.geom_size[geoms, :2], device=device, dtype=dtype))

    @classmethod
    def from_env(cls, env) -> CausalState:
        """Construct from the deployment G1 model without retaining the simulator."""
        env = env.unwrapped
        robot = env.scene["robot"]
        nominal = robot.data.default_joint_pos
        if not torch.equal(nominal, nominal[:1].expand_as(nominal)):
            raise ValueError("CausalState requires a shared nominal encoder offset")
        return cls(env.sim.mj_model, body_ids=robot.indexing.body_ids, body_names=tuple(robot.body_names),
                   joint_addresses=robot.indexing.joint_q_adr, joint_names=tuple(robot.joint_names),
                   nominal_joint_pos=nominal[0])

    def estimate_height(self, q_native: torch.Tensor, gravity_b: torch.Tensor) -> torch.Tensor:
        """Piecewise differentiable link height [...,1] at lowest-foot contact with a flat floor."""
        foot_pos, foot_quat = self.feet_fk(q_native)
        centers = foot_pos.index_select(-2, self.capsule_body_rows)
        rotations = matrix_from_quat(foot_quat.index_select(-2, self.capsule_body_rows))
        # Project onto down in each foot-link frame. Capsule support is radius + half-length * |cos|.
        down = F.normalize(gravity_b, dim=-1).unsqueeze(-2)
        down_foot = (down.unsqueeze(-2) @ rotations).squeeze(-2)
        center_down = (centers * down).sum(-1) + (self.capsule_pos * down_foot).sum(-1)
        radius, half_length = self.capsule_size.unbind(-1)
        extent = radius + half_length * (self.capsule_axis * down_foot).sum(-1).abs()
        return (center_down + extent).amax(dim=-1, keepdim=True)

    def _pelvis_relation(self, frame: torch.Tensor, q: torch.Tensor, ref_q: torch.Tensor):
        offsets, waist_quat = self.torso_fk(torch.stack((q, ref_q), dim=-2))
        waist, ref_waist = matrix_from_quat(waist_quat.squeeze(-2)).unbind(-3)
        relative_torso = _rotation_matrix(frame[..., TORSO_ROTATION])
        relative_pelvis = waist @ relative_torso @ ref_waist.transpose(-2, -1)
        return relative_pelvis, waist, offsets.squeeze(-2)

    def relative_pelvis_position(self, actor: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Decode reference-pelvis minus measured-pelvis XYZ in measured pelvis axes."""
        frame = _current_frame(actor, ACTOR_FRAME)
        sensors = _current_frame(gate, GATE_FRAME)
        if frame.shape[:-1] != sensors.shape[:-1]:
            raise ValueError("Actor and gate observations must have the same batch shape")
        q = sensors[..., 6:6 + JOINTS].index_select(-1, self.to_native) + self.nominal_joint_pos
        ref_q = frame[..., :JOINTS].index_select(-1, self.to_native)
        relative_pelvis, waist, offsets = self._pelvis_relation(frame, q, ref_q)
        actual_offset, reference_offset = offsets.unbind(-2)
        # Move from the measured pelvis to its torso, then to the reference torso
        # and back to its pelvis. Express all three terms in measured pelvis axes.
        torso_delta = (waist @ frame[..., TORSO_TRANSLATION, None]).squeeze(-1)
        reference_offset = (relative_pelvis @ reference_offset[..., None]).squeeze(-1)
        return actual_offset + torso_delta - reference_offset

    def forward(self, actor: torch.Tensor, gate: torch.Tensor, root_height: torch.Tensor | None = None) -> CausalInputs:
        """Decode the latest frame. `root_height` accepts an explicit local z for controlled audits."""
        frame = _current_frame(actor, ACTOR_FRAME)
        sensors = _current_frame(gate, GATE_FRAME)
        if frame.shape[:-1] != sensors.shape[:-1]:
            raise ValueError("Actor and gate observations must have the same batch shape")

        angular, gravity, q_offset, dq = sensors[..., :6 + 2 * JOINTS].split((3, 3, JOINTS, JOINTS), dim=-1)
        q = q_offset.index_select(-1, self.to_native) + self.nominal_joint_pos
        dq = dq.index_select(-1, self.to_native)
        # StableMimic measures the root inertial COM velocity, while native GenCoord uses the pelvis origin.
        linear = frame[..., COM_VELOCITY] - torch.cross(angular, self.pelvis_com_b.expand_as(angular), dim=-1)
        if root_height is None:
            root_height = self.estimate_height(q, gravity)
        elif root_height.shape == q.shape[:-1]:
            root_height = root_height.unsqueeze(-1)
        if root_height.shape != gravity[..., :1].shape:
            raise ValueError("Supply one root height per observation")
        rep_state = torch.cat((root_height.to(gravity), gravity, linear, angular, q, dq), dim=-1)

        ref_q = frame[..., :JOINTS].index_select(-1, self.to_native)
        ref_dq = frame[..., JOINTS:2 * JOINTS].index_select(-1, self.to_native)
        relative_pelvis, _, _ = self._pelvis_relation(frame, q, ref_q)
        return CausalInputs(rep_state, ref_q, ref_dq, relative_pelvis[..., :2].flatten(-2, -1))
