"""Prepare matched 50 Hz tracking and recovery references for the mjlab G1."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp


FPS = 50
FIELDS = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")


def model_joint_names(model: mujoco.MjModel) -> list[str]:
    return [model.joint(i).name.split("/")[-1] for i in range(model.njnt)
            if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False])).tolist()
    return list(zip(changes[::2], changes[1::2], strict=True))


def recovery_windows(position: np.ndarray, quaternion: np.ndarray) -> list[tuple[int, int, int]]:
    """Return separate ground-to-stand trajectories and an actual fallen frame in each."""
    up = 1 - 2 * (quaternion[:, 1] ** 2 + quaternion[:, 2] ** 2)
    fallen = (position[:, 2] < 0.47) & (up < np.cos(np.deg2rad(53)))
    standing = (position[:, 2] > 0.64) & (up > np.cos(np.deg2rad(34)))
    stands = [(a, b) for a, b in _segments(standing) if b - a >= round(0.30 * FPS)]
    windows = []
    previous = 0
    for a, b in stands:
        falls = [(i + previous, j + previous) for i, j in _segments(fallen[previous:a])
                 if j - i >= round(0.14 * FPS)]
        if falls:
            first = falls[0][0]
            low_frames = np.flatnonzero(fallen[first:a]) + first
            bottom = int(low_frames[np.argmin(position[low_frames, 2])])
            stop = min(b, a + round(0.50 * FPS))
            if 0.4 * FPS <= stop - first <= 17.0 * FPS:
                windows.append((first, stop, bottom - first))
        previous = b
    return windows


class GroundGeometry:
    """Lowest point of the collision primitives in the actual G1 training asset."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.addresses = model.jnt_qposadr[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
        active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.ids = np.flatnonzero(active & (model.geom_bodyid != 0))
        kinds = model.geom_type[self.ids]
        supported = (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
                     mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                     mujoco.mjtGeom.mjGEOM_CYLINDER)
        if not len(self.ids) or not np.isin(kinds, supported).all():
            raise ValueError("G1 ground audit requires primitive collision geometry")
        self.kinds = kinds
        self.sizes = model.geom_size[self.ids]

    def lowest(self, root_pos: np.ndarray, root_quat: np.ndarray, joints: np.ndarray) -> np.ndarray:
        minimum = np.empty(len(joints))
        for i, (position, orientation, angles) in enumerate(zip(root_pos, root_quat, joints, strict=True)):
            self.data.qpos[:3] = position
            self.data.qpos[3:7] = orientation
            self.data.qpos[self.addresses] = angles
            mujoco.mj_kinematics(self.model, self.data)
            axis = np.abs(self.data.geom_xmat[self.ids, 6:9])
            radius = self.sizes[:, 0]
            vertical = axis[:, 2]
            extent = np.select(
                [self.kinds == kind for kind in (mujoco.mjtGeom.mjGEOM_CAPSULE,
                                                mujoco.mjtGeom.mjGEOM_BOX,
                                                mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                                                mujoco.mjtGeom.mjGEOM_CYLINDER)],
                [radius + self.sizes[:, 1] * vertical, (axis * self.sizes).sum(axis=-1),
                 np.linalg.norm(axis * self.sizes, axis=-1),
                 self.sizes[:, 1] * vertical + radius * np.sqrt(np.maximum(0, 1 - vertical**2))],
                default=radius,
            )
            minimum[i] = np.min(self.data.geom_xpos[self.ids, 2] - extent)
        return minimum


def _smooth_lift(required: np.ndarray) -> np.ndarray:
    # Smooth fast contact-geometry changes while retaining the clearance bound.
    lift = np.maximum(required, gaussian_filter1d(required, sigma=2.0))
    step_limit = 0.80 / FPS
    for i in range(1, len(lift)):
        lift[i] = max(lift[i], lift[i - 1] - step_limit)
    for i in range(len(lift) - 2, -1, -1):
        lift[i] = max(lift[i], lift[i + 1] - step_limit)
    return lift


def _from_umr(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    # UMR's local exporter stores the name array with NumPy object dtype.
    with np.load(path, allow_pickle=True) as src:
        original = list(src["robot_joint_names"])
        if len(set(original)) != len(original):
            raise ValueError(f"Duplicate UMR joint names: {path}")
        order = [original.index(name) for name in names]
        qpos = np.asarray(src["qpos"], dtype=np.float64)
        source_fps = float(src["fps"].item())
        ground = float(src["ground_z"].item())
    if (qpos.ndim != 2 or qpos.shape[1] != 7 + len(original) or len(qpos) < 2
            or not np.isfinite(qpos).all() or not np.isfinite([source_fps, ground]).all() or source_fps <= 0):
        raise ValueError(f"Invalid UMR poses, frame rate or ground level: {path}")
    old_time = np.arange(len(qpos)) / source_fps
    time = np.arange(int(old_time[-1] * FPS) + 1) / FPS
    if len(time) < 2:
        raise ValueError(f"UMR motion is shorter than one control interval: {path}")
    def sample(matrix: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(time, old_time, col) for col in matrix.T], axis=1)

    pos = sample(qpos[:, :3])
    pos[:, 2] -= ground
    quat = Slerp(old_time, Rotation.from_quat(qpos[:, 3:7], scalar_first=True))(time)
    joints = sample(qpos[:, np.asarray(order) + 7])
    before = np.maximum(np.arange(len(time)) - 1, 0)
    after = np.minimum(np.arange(len(time)) + 1, len(time) - 1)
    angular = (quat[after] * quat[before].inv()).as_rotvec() / (time[after] - time[before])[:, None]
    return dict(zip(FIELDS, (pos, quat.as_quat(scalar_first=True), np.gradient(pos, 1 / FPS, axis=0),
                             angular, joints, np.gradient(joints, 1 / FPS, axis=0)), strict=True))


def _read(path: Path, names: list[str]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as src:
        if float(src["fps"].item()) != FPS:
            raise ValueError(f"Expected {FPS} Hz: {path}")
        original = list(src["joint_names"])
        if len(set(original)) != len(original):
            raise ValueError(f"Duplicate joint names: {path}")
        order = [original.index(name) for name in names]
        result = {field: np.array(src[field], dtype=np.float32, copy=True) for field in FIELDS}
    count = len(result["root_pos_w"])
    widths = (3, 4, 3, 3, len(original), len(original))
    if count < 2 or any(result[key].shape != (count, width) for key, width in zip(FIELDS, widths, strict=True)):
        raise ValueError(f"Incompatible motion frame or joint dimensions: {path}")
    if not np.allclose(np.linalg.norm(result["root_quat_w"], axis=1), 1, atol=1e-3):
        raise ValueError(f"Expected unit root quaternions: {path}")
    result["joint_pos"] = result["joint_pos"][:, order]
    result["joint_vel"] = result["joint_vel"][:, order]
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError(f"Nonfinite motion: {path}")
    return result


def _save(path: Path, values: dict[str, np.ndarray], names: list[str], fallen_frame: int = -1) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, fps=np.array([FPS]), joint_names=np.array(names),
                            fallen_frame=np.array([fallen_frame]),
                            **{name: value.astype(np.float32) for name, value in values.items()})


def prepare(source: Path, output: Path, umr: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-stablemimic-") as directory:
        staging = Path(directory) / "motions"
        staging.mkdir()
        report = _prepare_motions(source, staging, umr)
        staging.rename(output)
    return report


def _prepare_motions(source: Path, output: Path, umr: Path | None) -> dict:
    from mjlab.asset_zoo.robots import get_g1_robot_cfg

    model = get_g1_robot_cfg().build().compile()
    names = model_joint_names(model)
    geometry = GroundGeometry(model)
    track = sorted(source.glob("dance*.npz"))
    recovery = sorted(source.glob("fallAndGetUp*.npz"))
    if not track or not recovery:
        raise FileNotFoundError(f"Both dance and fallAndGetUp NPZ files are required in {source}")
    for name in ("tracking", "recovery", "recovery_raw", "umr"):
        (output / name).mkdir()

    report: dict = {"fps": FPS, "joint_names": names, "source": str(source.resolve()),
                    "tracking": [], "recovery": []}
    for path in track:
        values = _read(path, names)
        _save(output / "tracking" / path.name, values, names)
        report["tracking"].append({"file": path.name, "frames": len(values["joint_pos"])})

    limits = model.jnt_range[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]
    for path in recovery:
        original = _read(path, names)
        for number, (start, stop, bottom) in enumerate(recovery_windows(original["root_pos_w"], original["root_quat_w"])):
            clip = {key: value[start:stop].copy() for key, value in original.items()}
            name = f"{path.stem}_{number:03d}.npz"
            _save(output / "recovery_raw" / name, clip, names, bottom)
            raw_ground = geometry.lowest(clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"])
            joints = np.clip(clip["joint_pos"], limits[:, 0], limits[:, 1])
            ground = geometry.lowest(clip["root_pos_w"], clip["root_quat_w"], joints)
            lift = _smooth_lift(np.maximum(0.003 - ground, -0.04))
            clip["root_pos_w"][:, 2] += lift
            clip["root_lin_vel_w"][:, 2] = np.gradient(clip["root_pos_w"][:, 2], 1 / FPS)
            clip["joint_pos"] = joints
            clip["joint_vel"] = np.gradient(joints, 1 / FPS, axis=0)
            _save(output / "recovery" / name, clip, names, bottom)
            report["recovery"].append({"file": name, "source": path.name, "start": start, "end": stop,
                                       "fallen_frame": bottom, "raw_min_clearance_m": float(raw_ground.min()),
                                       "fixed_min_clearance_m": float((ground + lift).min()),
                                       "max_height_change_m": float(np.max(np.abs(lift)))})

    if not report["recovery"]:
        raise ValueError("The references contain no supported fallen-to-upright windows")
    if umr is not None:
        alt = _from_umr(umr, names)
        alt_ground = geometry.lowest(alt["root_pos_w"], alt["root_quat_w"], alt["joint_pos"])
        _save(output / "umr" / "dance1_subject2.npz", alt, names)
        report["umr"] = {"file": str(umr.resolve()), "frames": len(alt_ground),
                         "min_clearance_m": float(alt_ground.min())}
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


class MotionBank:
    """Contiguous per-frame tensors and clip boundaries, in mjlab joint order."""

    def __init__(self, paths: list[str], fk, device: str):
        from mjlab.tasks.tracking.mdp.commands import MotionLoader

        if not paths:
            raise ValueError("Empty motion library")
        self.data = MotionLoader(paths, fk, device="cpu")
        self.ends = self.data.motion_ends.to(device)
        self.starts = torch.cat((self.ends.new_zeros(1), self.ends[:-1]))
        self.clip_id = torch.repeat_interleave(torch.arange(len(paths), device=device), self.ends - self.starts)
        body_batches = []
        for ids in torch.arange(self.data.time_step_total).split(4096):
            body_batches.append(self.data.body_state(ids))
        self.body = tuple(torch.cat(tensors).to(device) for tensors in zip(*body_batches, strict=True))
        self.states = torch.cat(tuple(getattr(self.data, key) for key in FIELDS), dim=-1).to(device)
        bottoms = []
        for path in paths:
            with np.load(path, allow_pickle=False) as src:
                bottoms.append(int(src["fallen_frame"].item()) if "fallen_frame" in src else -1)
        self.bottoms = self.starts + torch.tensor(bottoms, device=device)
        self.num_frames = self.data.time_step_total
        self.names = [Path(path).stem for path in paths]
        self.joint_names = list(fk.joint_names)
        del self.data
