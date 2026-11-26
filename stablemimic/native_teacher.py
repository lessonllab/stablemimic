"""Evaluate an official GenCoord motion teacher in a StableMimic environment."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from stablemimic.model_experiment import DEFAULT_OFFICIAL, official_source
from stablemimic.motions import FPS
from stablemimic.task import POLICY_JOINTS, reference


JOINTS = len(POLICY_JOINTS)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_checkpoint(checkpoint: Path, config: Path | None) -> tuple[dict, dict, dict, dict | None]:
    path = checkpoint.resolve(strict=True)
    actor_path = path / "actor.pt" if path.is_dir() else path
    saved = torch.load(actor_path, map_location="cpu", weights_only=True)
    actor = saved.get("actor", saved)
    config_source = str(actor_path) + "#runner_cfg"
    if config is None and not saved.get("runner_cfg"):
        candidates = [actor_path.parent / name for name in ("run_config.json", "paper_config.json", "config.json")]
        candidates = [candidate for candidate in candidates if candidate.is_file()]
        if len(candidates) != 1:
            raise ValueError("Supply the original runner config for an actor-only checkpoint")
        config = candidates[0]
    if config is not None:
        config = config.resolve(strict=True)
        config_source = str(config)
        raw_config = json.loads(config.read_text())
        raw = raw_config.get("runner_cfg", raw_config)
    else:
        raw = saved["runner_cfg"]
    if not isinstance(raw, dict) or not raw:
        raise ValueError("The teacher runner config is empty")
    provenance = {
        "checkpoint": str(actor_path),
        "sha256": _sha256(actor_path),
        "artifact_format": "training_bundle" if "actor" in saved else "actor_state_dict",
        "runner_config": config_source,
        "runner_config_sha256": hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    if "step" in saved:
        provenance["saved_step"] = saved["step"]
    for name in ("iteration", "physical_steps", "initialization", "actor_inputs"):
        if name in saved:
            provenance[name] = saved[name]
        elif config is not None and name in raw_config:
            provenance[name] = raw_config[name]
    if "motion_file" in saved:
        provenance["source_motion_library"] = saved["motion_file"]
    elif config is not None:
        motion_path = raw_config.get("motion_file", raw_config.get("data"))
        if motion_path is not None:
            provenance["source_motion_library"] = motion_path
    world_model = saved.get("world_model")
    if world_model is None and actor_path.name == "actor.pt":
        model_path = actor_path.with_name("world_model.pt")
        if model_path.is_file():
            world_model = torch.load(model_path, map_location="cpu", weights_only=True)
            provenance["pd_checkpoint"] = {"path": str(model_path), "sha256": _sha256(model_path)}
    return actor, {"runner_cfg": raw}, provenance, world_model


class NativeTeacher:
    """A frozen official actor with its native reference lookahead.

    The input builder reads the current StableMimic physics and motion time.
    The resulting teacher inputs are separate from the StableMimic observations.
    """

    def __init__(self, env, actor, representation, motion, provenance, feedback_bridge=None):
        self._env = env
        self._task = reference(env)
        self.actor = actor
        self.representation = representation
        self._motion = motion
        self.provenance = provenance
        self._feedback_bridge = feedback_bridge

    @classmethod
    def from_checkpoint(cls, env, checkpoint: Path, *, config: Path | None = None,
                        official_src: Path = DEFAULT_OFFICIAL) -> NativeTeacher:
        """Load a GenCoord rep-state motion actor, including its empirical normalizers."""
        upstream = official_source(official_src)
        from supermimic.representations import (
            GOAL_FRAME_STRIDE, GOAL_REL_ORI_DIM, GOAL_REL_POS_DIM, NUM_GOAL_FRAMES, create_representation,
        )
        from supermimic.runners.run_config import load_runner_cfg
        from supermimic.runners.supermimic_runner import build_actor

        env = env.unwrapped
        task = reference(env)
        robot = task.robot
        if not math.isclose(env.step_dt, 1 / FPS, abs_tol=1e-8):
            raise ValueError(f"The official motion teacher requires {FPS} Hz control")
        names = tuple(robot.joint_names)
        drive = env.action_manager.get_term("joint_pos")
        if (set(names) != set(POLICY_JOINTS) or len(names) != JOINTS
                or tuple(task.tracking.joint_names) != names or tuple(drive.target_names) != names):
            raise ValueError("The teacher requires the matched G1 articulation and native command order")
        state, raw_config, provenance, world_model = _read_checkpoint(checkpoint, config)
        cfg = load_runner_cfg(raw_config)
        if (cfg.representation, cfg.actor_obs, cfg.history_length) != ("gencoord", "rep_state", 1):
            raise ValueError("The native tracking teacher requires GenCoord rep-state with one history frame")
        if world_model is not None:
            dynamics = world_model["dynamics"]
            for key, value in (("action_scale", drive.scale), ("action_offset", drive.offset)):
                expected = dynamics[key].reshape(1, JOINTS).to(env.device)
                actual = torch.as_tensor(value, device=env.device).broadcast_to((env.num_envs, JOINTS))
                if not torch.equal(expected.expand_as(actual), actual):
                    raise ValueError(f"The teacher checkpoint has different G1 {key}")

        rep = create_representation(
            "gencoord", 13 + 2 * JOINTS, JOINTS, env.step_dt, env.cfg.decimation,
            robot.data.default_joint_pos[0].clone(), actor_obs_mode="rep_state",
        ).to(env.device)
        goal_dim = NUM_GOAL_FRAMES * 2 * JOINTS + GOAL_REL_POS_DIM + GOAL_REL_ORI_DIM
        with torch.random.fork_rng(devices=[]):
            actor = build_actor(cfg, SimpleNamespace(representation=rep, num_goals=goal_dim, num_actions=JOINTS),
                                str(env.device))
        inputs = provenance.get("actor_inputs", {})
        pelvis_feedback = inputs.get("pelvis_feedback", False)
        if not pelvis_feedback:
            actor.load_state_dict(state, strict=True)
        if inputs.get("goal") == "current_repeated":
            from stablemimic.causal_training import constrain_causal_motion_actor

            height = inputs["fixed_root_height"]
            constrain_causal_motion_actor(actor, hide_root_height=height is not None, root_height=height or 0.0)
            provenance["actor_fixed_root_height"] = height
        elif inputs.get("goal", "native_lookahead") != "native_lookahead":
            raise ValueError(f"Unsupported native actor inputs in checkpoint: {inputs}")
        feedback_bridge = None
        if pelvis_feedback:
            from stablemimic.causal_state import CausalState
            from stablemimic.pelvis_feedback import install_pelvis_feedback

            feedback = install_pelvis_feedback(actor)
            actor.load_state_dict(state, strict=True)
            feedback_bridge = CausalState.from_env(env)
            provenance["pelvis_feedback"] = {
                "position_frame": "measured_pelvis", "channels": ["x_m", "y_m", "z_m"],
                "max_raw_action_delta": float(feedback.action_bound), "position_scale_m": float(feedback.position_scale),
            }
        actor.set_slot_mix({"motion": 1.0})
        actor.eval().requires_grad_(False)
        provenance.update(
            official=upstream, representation=cfg.representation, actor_obs=cfg.actor_obs,
            history_length=cfg.history_length, goal_frames=NUM_GOAL_FRAMES,
            goal_stride=GOAL_FRAME_STRIDE, first_goal="current_command_frame",
            native_joint_names=list(names), output_joint_names=list(POLICY_JOINTS),
            pd_parameters_verified=world_model is not None,
            observation_normalizer_samples=int(actor.obs_normalizer.count),
            motion_normalizer_samples=int(actor.goal_normalizers["motion"].count),
        )

        motion = None
        if feedback_bridge is None:
            track = task.tracking
            motion = SimpleNamespace(motion_ends=track.ends, root_pos_w=track.states[:, :3],
                                     root_quat_w=track.states[:, 3:7], joint_pos=track.states[:, 13:13 + JOINTS],
                                     joint_vel=track.states[:, 13 + JOINTS:])
        return cls(env, actor, rep, motion, provenance, feedback_bridge=feedback_bridge)

    @torch.no_grad()
    def observations(self, env):
        """Build the official motion input at t using the current physical state."""
        from supermimic.representations import assemble_anchor_window, motion_anchor_window, motion_goal_window
        from supermimic.tasks.task_spec import build_actor_obs_td

        if env.unwrapped is not self._env:
            raise ValueError("Build a native teacher for the supplied environment")
        if self._feedback_bridge is not None:
            from stablemimic.pelvis_feedback import motion_goal_with_pelvis_error

            obs = self._env.observation_manager.compute()
            policy, gate = obs["actor"], obs["gate"]
            height = torch.full_like(policy[..., :1], self.provenance["actor_fixed_root_height"])
            current = self._feedback_bridge(policy, gate, root_height=height)
            xyz = self._feedback_bridge.relative_pelvis_position(policy, gate)
            goal = motion_goal_with_pelvis_error(current.current_goal, xyz)
            return build_actor_obs_td({"motion": goal}, current.rep_state[:, None])
        data = self._task.robot.data
        position = data.root_link_pos_w - self._env.scene.env_origins
        quat = data.root_link_quat_w
        full_state = torch.cat((position, quat, data.joint_pos, data.root_link_lin_vel_w,
                                data.root_link_ang_vel_w, data.joint_vel), dim=-1)
        t = self._task.track_frame
        target_pos, target_quat = motion_anchor_window(self._motion, t)
        _, relative_ori = assemble_anchor_window(position, quat, target_pos, target_quat)
        goal = torch.cat((motion_goal_window(self._motion, t), relative_ori), dim=-1)
        state = self.representation.represent(full_state)
        return build_actor_obs_td({"motion": goal}, state[:, None])

    @torch.no_grad()
    def act(self, env) -> torch.Tensor:
        """Return raw teacher actions in the order expected by StableMimicEnv.step."""
        native_actions = self.actor(self.observations(env))
        return native_actions.index_select(-1, self._task.to_policy)

    def routing(self, _obs) -> tuple[torch.Tensor, None]:
        """Expose deterministic actions to the existing physics benchmark."""
        return self.act(self._env), None
