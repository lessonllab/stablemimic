"""Batched G1 ground clearance for perturbed recovery resets."""

import mujoco
import numpy as np
import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul


GROUND_CLEARANCE = 0.003


class GroundedResetGeometry:
    def __init__(self, model: mujoco.MjModel, body_ids: torch.Tensor,
                 joint_q_adr: torch.Tensor, device: str):
        body_ids = body_ids.cpu()
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        geoms = np.flatnonzero(collidable & np.isin(model.geom_bodyid, body_ids.numpy()))
        geom_bodies, body_rows = np.unique(model.geom_bodyid[geoms], return_inverse=True)
        rows_by_id = {int(body_id): row for row, body_id in enumerate(body_ids)}
        fk_rows = torch.tensor([rows_by_id[body_id] for body_id in geom_bodies])
        supported = (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
                     mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                     mujoco.mjtGeom.mjGEOM_CYLINDER)
        kinds = model.geom_type[geoms]
        if not len(geoms) or not np.isin(kinds, supported).all():
            raise ValueError("Grounded resets require primitive collision geometry")
        self.fk = ForwardKinematics(model, body_ids, joint_q_adr.cpu(), fk_rows, device=device)
        self.geom_bodies = torch.as_tensor(body_rows, device=device)
        self.capsules, self.boxes, self.ellipsoids, self.cylinders = (
            torch.as_tensor(kinds == int(kind), device=device) for kind in supported[1:]
        )
        self.geom_size = torch.as_tensor(model.geom_size[geoms], dtype=torch.float32, device=device)
        self.geom_pos = torch.as_tensor(model.geom_pos[geoms], dtype=torch.float32, device=device)
        self.geom_quat = torch.as_tensor(model.geom_quat[geoms], dtype=torch.float32, device=device)
        self.world_up = torch.tensor([0.0, 0.0, 1.0], device=device)

    def lowest(self, root_pos: torch.Tensor, root_quat: torch.Tensor, joints: torch.Tensor) -> torch.Tensor:
        """Return the minimum world z of a robot's collision geometry for each pose."""
        zero_vel = torch.zeros_like(root_pos)
        body_pos, body_quat, _, _ = self.fk(root_pos, root_quat, joints, zero_vel, zero_vel, torch.zeros_like(joints))
        geom_body_quat = body_quat[:, self.geom_bodies]
        center_offset = self.geom_pos.expand(root_pos.shape[0], -1, -1)
        center = body_pos[:, self.geom_bodies] + quat_apply(geom_body_quat, center_offset)
        orientation = quat_mul(geom_body_quat, self.geom_quat.expand_as(geom_body_quat))
        up = quat_apply_inverse(orientation, self.world_up.expand_as(center)).abs()

        radius = self.geom_size[:, 0]
        half_length = self.geom_size[:, 1]
        vertical = up[..., 2]
        extent = torch.where(self.capsules, radius + half_length * vertical, radius)
        extent = torch.where(self.boxes, (up * self.geom_size).sum(-1), extent)
        ellipsoid = (up * self.geom_size).norm(dim=-1)
        extent = torch.where(self.ellipsoids, ellipsoid, extent)
        cylinder = half_length * vertical + radius * (1.0 - vertical.square()).clamp_min(0.0).sqrt()
        extent = torch.where(self.cylinders, cylinder, extent)
        return (center[..., 2] - extent).amin(dim=-1)
