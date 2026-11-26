"""Replay the public 36-frame check fixture through the CPU mjlab policy path.

Use the same isolated Python interpreter as run_stablemimic.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from stablemimic.cli import _actor  # noqa: E402
from stablemimic.policy import initialize_from_onnx  # noqa: E402
from stablemimic.task import ACTION_CLIP, HISTORY, make_env, reference  # noqa: E402


DDS_JOINTS = (
    *(f"{side}_{joint}_joint" for side in ("left", "right") for joint in (
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
    )),
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    *(f"{side}_{joint}_joint" for side in ("left", "right") for joint in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw",
    )),
)
ATOL = 3e-4


def _record_error(errors: dict[str, float], key: str, actual, expected) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0.0, err_msg=key)
    errors[key] = max(errors.get(key, 0.0), float(np.abs(actual - expected).max()))


def _check_drive(env, fixture, metadata):
    command = reference(env)
    robot = command.robot
    model = env.sim.mj_model
    robot_order = [robot.joint_names.index(name) for name in DDS_JOINTS]
    joint_ids = robot.indexing.joint_ids[robot_order].numpy()
    dofs = model.jnt_dofadr[joint_ids]
    actuator_for_joint = {joint: index for index, joint in enumerate(model.actuator_trnid[:, 0])}
    actuators = [actuator_for_joint[joint] for joint in joint_ids]
    position_action = env.action_manager.get_term("joint_pos")
    action_order = [position_action.target_names.index(name) for name in DDS_JOINTS]
    policy_order = [metadata["joint_names"].index(name) for name in DDS_JOINTS]
    errors = {}
    for key, actual in {
        "nominal_joint_positions": robot.data.default_joint_pos[0, robot_order],
        "action_scale": position_action.scale[0, action_order],
    }.items():
        _record_error(errors, key, actual, np.asarray(metadata[key])[policy_order])
    _record_error(errors, "action_clip", ACTION_CLIP, metadata["action_clip"])
    for key, actual in {
        "stiffness": model.actuator_gainprm[actuators, 0],
        "damping": -model.actuator_biasprm[actuators, 2],
        "armature": model.dof_armature[dofs],
        "joint_effort_limit": model.actuator_forcerange[actuators, 1],
    }.items():
        _record_error(errors, key, actual, fixture["drive_dds"][key])
    return errors


def _write_frame(env, command, row, dds_to_robot, com_offset, torso_offset):
    robot = command.robot
    q, dq = (np.array(row[key])[dds_to_robot] for key in ("q", "dq"))
    pelvis_rot = Rotation.from_matrix(np.array(row["pelvis_rotation"]).reshape(3, 3))
    waist_yaw = row["q"][DDS_JOINTS.index("waist_yaw_joint")]
    offset = pelvis_rot.apply(Rotation.from_euler("z", waist_yaw).apply(torso_offset))
    pelvis_pos = np.asarray(row["torso_position_world"]) - offset
    omega = np.asarray(row["pelvis_omega_world"])
    # mjlab writes the pelvis link origin velocity while the fixture reports COM velocity.
    origin_vel = np.asarray(row["pelvis_velocity_world"]) - np.cross(omega, pelvis_rot.apply(com_offset))
    root = np.concatenate((pelvis_pos, pelvis_rot.as_quat(scalar_first=True), origin_vel, omega))
    robot.write_root_state_to_sim(torch.from_numpy(root).float()[None])
    robot.write_joint_state_to_sim(torch.from_numpy(q).float()[None], torch.from_numpy(dq).float()[None])
    env.sim.forward()

    frame = int(command.track_frame[0])
    states = command.tracking.states
    states[frame, 13:42] = states.new_tensor(np.asarray(row["reference_q"])[dds_to_robot])
    states[frame, 42:] = states.new_tensor(np.asarray(row["reference_dq"])[dds_to_robot])
    body_pos, body_quat, *_ = command.tracking.body
    body_pos[frame, command.torso] = body_pos.new_tensor(row["reference_torso_position_world"]) - env.scene.env_origins[0]
    reference_rot = Rotation.from_matrix(np.array(row["reference_torso_rotation"]).reshape(3, 3))
    body_quat[frame, command.torso] = body_quat.new_tensor(reference_rot.as_quat(scalar_first=True))
    command._update_command()
    return env.observation_manager.compute(update_history=True)


def _check_sequence(env, actor, onnx_actor, sequence):
    command = reference(env)
    robot = command.robot
    dds_to_robot = np.array([DDS_JOINTS.index(name) for name in robot.joint_names])
    robot_to_dds = np.argsort(dds_to_robot)
    model = env.sim.mj_model
    com_offset = model.body_ipos[robot.indexing.root_body_id]
    torso_offset = model.body_pos[model.body("robot/waist_roll_link").id]
    env.reset()
    env.observation_manager.reset()
    command.xy.zero_()
    errors = {}
    steps = sequence["steps"]
    for index, row in enumerate(steps):
        obs = _write_frame(env, command, row, dds_to_robot, com_offset, torso_offset)
        window = [steps[max(index - age, 0)] for age in range(HISTORY - 1, -1, -1)]
        expected_policy = np.array([step["policy_frame"] for step in window], dtype=np.float32).reshape(1, -1)
        expected_gate = np.array([step["gate_frame"] for step in window], dtype=np.float32).reshape(1, -1)
        action, weights = actor.routing(obs)
        expected_action, expected_weights = onnx_actor.run(None, {"policy": expected_policy, "gate": expected_gate})
        _record_error(errors, "policy_observation", obs["actor"], expected_policy)
        _record_error(errors, "gate_observation", obs["gate"], expected_gate)
        _record_error(errors, "onnx_action", expected_action[0], row["action"])
        _record_error(errors, "onnx_gate_weights", expected_weights[0], row["gate_weights"])
        _record_error(errors, "mjlab_action", action[0], row["action"])
        _record_error(errors, "mjlab_gate_weights", weights[0], row["gate_weights"])
        env.action_manager.process_action(action[:, command.to_robot].clamp(-ACTION_CLIP, ACTION_CLIP))
        env.action_manager.apply_action()
        _record_error(errors, "joint_position_target", robot.data.joint_pos_target[0, robot_to_dds], row["target_dds"])
        # Follow the fixture's action feedback so each recorded state can be compared independently.
        previous = action.new_tensor(row["action"])[None, command.to_robot]
        env.action_manager.process_action(previous.clamp(-ACTION_CLIP, ACTION_CLIP))
    return {"frames": len(steps), "max_absolute_error": errors}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path, help="Public model_34500.onnx")
    parser.add_argument("--fixture", required=True, type=Path, help="Public checks/model_34500.json")
    parser.add_argument("--data", type=Path, default=ROOT / "motion_data_npz/stablemimic_v1")
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())
    digest = hashlib.sha256(args.onnx.read_bytes()).hexdigest()
    if fixture["format"] != "g1-stablemimic-check-v1" or fixture["onnx_sha256"] != digest:
        parser.error("The public fixture does not describe this ONNX file")
    tracking = sorted((args.data / "tracking").glob("*.npz"))
    recovery = sorted((args.data / "recovery").glob("*.npz"))
    if not tracking or not recovery:
        parser.error("The data directory must contain prepared tracking and recovery clips")

    torch.set_num_threads(1)
    onnx_actor = ReferenceEvaluator(onnx.load(args.onnx))
    env = make_env([str(tracking[0])], [str(recovery[0])], num_envs=1, device="cpu", seed=1, evaluation=True)
    try:
        obs, _ = env.reset()
        actor = _actor(obs, "cpu").eval()
        metadata = initialize_from_onnx(actor, args.onnx)
        report = {
            "onnx_sha256": digest,
            "drive_max_absolute_error": _check_drive(env, fixture, metadata),
            "sequences": {
                seq["name"]: _check_sequence(env, actor, onnx_actor, seq)
                for seq in fixture["sequences"]
            },
        }
        print(json.dumps(report, indent=2, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
