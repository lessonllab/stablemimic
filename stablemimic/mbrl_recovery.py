"""Isolated native GenCoord recovery training with deployable feedback only."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
from math import cos, radians
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from torch import nn

from stablemimic.causal_state import CausalState
from stablemimic.grounded_reset import GROUND_CLEARANCE, GroundedResetGeometry
from stablemimic.motions import FPS
from stablemimic.task import POLICY_JOINTS, reference, standing


RECOVERY_CLIPS = 92
FIXED_HEIGHT = 0.75
ACTOR_INPUTS = {"goal": "constant", "fixed_root_height": FIXED_HEIGHT}
VELOCITY_FIELDS = ("root_lin_vel_w", "root_ang_vel_w", "joint_vel")


@dataclass(frozen=True)
class RecoveryBank:
    files: tuple[str, ...]
    fallen_frames: tuple[int, ...]
    movement_frames: tuple[int, ...]
    hold_steps: int


def prepare_recovery_bank(paths: list[Path], output: Path, *, hold_steps: int = FPS) -> RecoveryBank:
    """Prepare each hidden recovery clip with an additional stationary standing target."""
    if len(paths) != RECOVERY_CLIPS or len({p.name for p in paths}) != RECOVERY_CLIPS or hold_steps < FPS:
        raise ValueError("Use all 92 distinct prepared recovery clips and at least one second of standing")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".mbrl-recovery-") as temp:
        stages = Path(temp) / "bank"
        stages.mkdir()
        bank = _prepare_reference(paths, stages, output, hold_steps)
        stages.rename(output)
        return bank


def _prepare_reference(paths, storage, output, hold_steps):
    motion_files, bottoms, endings, records = [], [], [], []
    for source in sorted(paths):
        with np.load(source, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
        bottom = int(data["fallen_frame"].item())
        position = data["root_pos_w"]
        up = 1 - 2 * np.square(data["root_quat_w"][:, 1:3]).sum(axis=-1)
        upright = (position[:, 2] >= 0.64) & (up >= cos(radians(28)))
        if int(data["fps"].item()) != FPS or not 0 <= bottom < len(position):
            raise ValueError(f"Invalid recovery clock or fallen frame in {source.name}")
        upright[:bottom + 1] = False
        candidates = np.flatnonzero(upright)
        if not len(candidates):
            raise ValueError(f"{source.name} has no final upright target")
        last = int(candidates[-1])
        for key in ("root_pos_w", "root_quat_w", "joint_pos", *VELOCITY_FIELDS):
            motion = data[key][:last + 1]
            if key in VELOCITY_FIELDS:
                motion[-1] = 0
            data[key] = np.concatenate((motion, np.repeat(motion[-1:], hold_steps, axis=0)))
        target = output / source.name
        np.savez_compressed(storage / source.name, **data)
        motion_files.append(str(target.resolve()))
        bottoms.append(bottom)
        endings.append(last + 1)
        records.append({"clip": source.name, "source": str(source.resolve()), "start": bottom,
                        "standing_frame": last, "source_frames": len(position)})
    (storage / "manifest.json").write_text(json.dumps({"hold_steps": hold_steps, "clips": records}, indent=2) + "\n")
    return RecoveryBank(tuple(motion_files), tuple(bottoms), tuple(endings), hold_steps)


@dataclass(kw_only=True)
class RecoveryMotionCfg(MotionCommandCfg):
    fallen_frames: tuple[int, ...]
    movement_frames: tuple[int, ...]
    static_fraction: float = 0.5
    static_evaluation: bool = False

    def build(self, env):
        return RecoveryMotionCommand(self, env)


class RecoveryMotionCommand(MotionCommand):
    cfg: RecoveryMotionCfg

    def __init__(self, cfg: RecoveryMotionCfg, env):
        super().__init__(cfg, env)
        starts = torch.cat((self.motion.motion_ends.new_zeros(1), self.motion.motion_ends[:-1]))
        self.bottoms = starts + torch.as_tensor(cfg.fallen_frames, device=self.device)
        self.last_moving = starts + torch.as_tensor(cfg.movement_frames, device=self.device) - 1
        self.reset_frames = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.static_resets = torch.zeros_like(self.reset_frames, dtype=torch.bool)
        self.reset_lift = torch.zeros(self.num_envs, device=self.device)
        indexing = self.robot.indexing
        geometry = GroundedResetGeometry(env.sim.mj_model, indexing.body_ids, indexing.joint_q_adr, self.device)
        self.minimum_z = geometry.lowest
        if torch.device(self.device).type == "cuda":
            self.minimum_z = torch.compile(self.minimum_z, fullgraph=True, dynamic=True)

    def _resample_command(self, env_ids: torch.Tensor):
        count = len(env_ids)
        if self.cfg.static_evaluation:
            clip = env_ids % len(self.bottoms)
            static = torch.ones_like(clip, dtype=torch.bool)
        else:
            clip = torch.randint(len(self.bottoms), (count,), device=self.device)
            static = torch.rand(count, device=self.device) < self.cfg.static_fraction
        bottom = self.bottoms[clip]
        moving = bottom + (torch.rand(count, device=self.device) * (self.last_moving[clip] - bottom + 1)).long()
        frames = torch.where(static, bottom, moving)
        self.set_time_steps(env_ids, frames)
        shift = self._env.scene.env_origins[env_ids]
        pos = self.motion.root_pos_w[frames] + shift
        quat = self.motion.root_quat_w[frames]
        low, high = self.robot.data.soft_joint_pos_limits[env_ids].unbind(-1)
        joints = self.motion.joint_pos[frames].clamp(low, high)
        lift = (shift[:, 2] + GROUND_CLEARANCE - self.minimum_z(pos, quat, joints)).clamp_min(0.0)
        pos[:, 2] += lift
        mask = static[:, None]
        self._write_reference_state_to_sim(
            env_ids, pos, quat, torch.where(mask, 0.0, self.motion.root_lin_vel_w[frames]),
            torch.where(mask, 0.0, self.motion.root_ang_vel_w[frames]), joints,
            torch.where(mask, 0.0, self.motion.joint_vel[frames]),
        )
        self.reset_frames[env_ids] = frames
        self.static_resets[env_ids] = static
        self.reset_lift[env_ids] = lift
        self._pending_forward = True


def make_recovery_env(bank: RecoveryBank, *, num_envs: int, device: str, seed: int,
                      static_fraction: float = 0.5, static_evaluation: bool = False):
    """Build an original native tracking plant driven solely by the hidden recovery bank."""
    import supermimic.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from supermimic.scripts.train_utils import create_env

    if not 0 <= static_fraction <= 1 or not num_envs > 0:
        raise ValueError("Invalid recovery reset fraction or number of environments")
    env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
    native = env_cfg.commands["motion"]
    args = {key.name: getattr(native, key.name) for key in fields(native)}
    args.update(motion_file=list(bank.files), sampling_mode="uniform", resampling_time_range=(1e8, 1e8))
    env_cfg.commands["motion"] = RecoveryMotionCfg(
        **args, fallen_frames=bank.fallen_frames, movement_frames=bank.movement_frames,
        static_fraction=static_fraction, static_evaluation=static_evaluation,
    )
    env_cfg.seed = seed
    env_cfg.episode_length_s = max(env_cfg.episode_length_s, (max(bank.movement_frames) + bank.hold_steps) / FPS)
    # Keep one supported, degenerate upstream sim-context event. No physical DR
    # changes the nominal static start or its drive calibration.
    bias = env_cfg.events["encoder_bias"]
    bias.params["bias_range"] = (0.0, 0.0)
    env_cfg.events = {"encoder_bias": bias}
    return create_env(env_cfg, num_envs, device)


def constrain_recovery_actor(actor):
    """Restrict real and imagined actor inputs through their shared native normalizers."""
    from supermimic.models import _CudaGraphNormalization
    from stablemimic.causal_training import NATIVE_GOAL, constrain_causal_motion_actor

    class ConstantGoal(_CudaGraphNormalization):
        def forward(self, goal):
            return torch.zeros_like(goal)

        @torch.jit.unused
        @torch.no_grad()
        def update(self, goal):
            super().update(torch.zeros_like(goal))

    constrain_causal_motion_actor(actor, hide_root_height=True, root_height=FIXED_HEIGHT)
    old = actor.goal_normalizers["motion"]
    constant = ConstantGoal(NATIVE_GOAL, eps=old.eps, until=old.until).to(old._mean)
    constant.train(old.training)
    actor.goal_normalizers["motion"] = constant
    return actor


def install_recovery_training(runner, checkpoint: Path, *, model_warmup_ticks: int = 256) -> dict:
    """Warm only the actor from the local scratch teacher and delay actor updates."""
    if model_warmup_ticks < 0 or runner.cfg.sampling_mode != "uniform":
        raise ValueError("Use uniform recovery sampling and nonnegative model warmup")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = json.loads((checkpoint.parent / "config.json").read_text())
    if (saved["task_id"] != "SuperMimic-GenCoord-G1" or saved["initialization"] is not None
            or config.get("initialization") is not None or len(config["motion_files"]) != 21
            or any("getup" in Path(p).stem.lower() for p in config["motion_files"])):
        raise ValueError("Recovery warm start requires the clean local scratch tracking teacher")
    actor = runner.policy_learner.actor
    actor.load_state_dict(saved["actor"], strict=True)
    constrain_recovery_actor(actor)
    update = runner.policy_learner.update

    def update_after_model_warmup():
        if runner.env.unwrapped.common_step_counter < model_warmup_ticks:
            return {}
        return update()

    runner.policy_learner.update = update_after_model_warmup
    with checkpoint.open("rb") as stream:
        actor_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"source_actor": str(checkpoint.resolve()), "source_actor_sha256": actor_sha,
            "source_actor_iteration": saved["iteration"], "world_model": "fresh", "critic": "fresh",
            "actor_goal": "constant", "actor_root_height": FIXED_HEIGHT, "model_warmup_ticks": model_warmup_ticks}


def recovery_actor_snapshot(runner, initialization: dict) -> dict:
    """Return the isolated actor artifact and deployment input metadata."""
    ticks = runner.env.unwrapped.common_step_counter
    drive = runner.action_manager.get_term("joint_pos")
    drive_parameters = {name: torch.as_tensor(getattr(drive, name)).broadcast_to((runner.env.num_envs, 29))[0]
                        for name in ("scale", "offset")}
    return {"task_id": "SuperMimic-GenCoord-G1", "runner_cfg": asdict(runner.cfg), "iteration": ticks,
            "physical_steps": ticks * runner.env.num_envs, "initialization": initialization,
            "actor_inputs": dict(ACTOR_INPUTS), "actor": runner.policy_learner.actor.state_dict(),
            "drive_parameters": drive_parameters}


class RecoveryDeployment(nn.Module):
    """Frozen native recovery expert driven by ordinary StableMimic observations."""

    def __init__(self, env, actor):
        super().__init__()
        from stablemimic.causal_training import NATIVE_GOAL

        self.bridge = CausalState.from_env(env)
        self.normalizer = actor.obs_normalizer
        self.decoder = actor.decoder
        with torch.no_grad():
            goal = self.normalizer._mean.new_zeros(1, NATIVE_GOAL)
            self.register_buffer("latent", actor.encoders["motion"](goal).tanh())
            self.register_buffer("to_policy", reference(env).to_policy.clone())

    def forward(self, actor: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        height = torch.full_like(actor[..., :1], FIXED_HEIGHT)
        rep = self.bridge(actor, gate, root_height=height).rep_state
        latent = self.latent.expand(*rep.shape[:-1], -1)
        actions = self.decoder(torch.cat((latent, self.normalizer(rep)), dim=-1))
        return actions.index_select(-1, self.to_policy)

    def routing(self, obs):
        return self(obs["actor"], obs["gate"]), None


class RecoveryMixture(nn.Module):
    """Blend the normal tracker and native recovery using the frozen local StableMimic gate."""

    def __init__(self, nominal, recovery: RecoveryDeployment, local_actor):
        super().__init__()
        self.nominal = nominal
        self.recovery = recovery
        self.normalizer = local_actor.obs_normalizer
        self.gate = local_actor.mlp.gate

    def forward(self, actor: torch.Tensor, gate: torch.Tensor):
        from stablemimic.policy import GATE_SIZE, Mixture

        features = self.normalizer(torch.cat((actor, gate), dim=-1))
        return Mixture.blend(self.nominal(actor, gate), self.recovery(actor, gate),
                             self.gate(features[..., -GATE_SIZE:]))

    def routing(self, obs):
        return self(obs["actor"], obs["gate"])


def load_recovery_deployment(env, checkpoint: Path, *, official_src: Path | None = None) -> RecoveryDeployment:
    """Load a native recovery actor into the existing hardware-compatible observation interface."""
    from stablemimic.model_experiment import DEFAULT_OFFICIAL, official_source

    official_source(DEFAULT_OFFICIAL if official_src is None else official_src)
    from supermimic.representations import create_representation
    from supermimic.runners.run_config import load_runner_cfg
    from supermimic.runners.supermimic_runner import build_actor

    env = env.unwrapped
    task = reference(env)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = load_runner_cfg({"runner_cfg": saved["runner_cfg"]})
    if (saved["task_id"] != "SuperMimic-GenCoord-G1" or saved["actor_inputs"] != ACTOR_INPUTS
            or (cfg.representation, cfg.actor_obs, cfg.history_length) != ("gencoord", "rep_state", 1)
            or abs(env.step_dt - 1 / FPS) > 1e-8 or set(task.robot.joint_names) != set(POLICY_JOINTS)):
        raise ValueError("The recovery checkpoint or simulator has an incompatible actor contract")
    drive = env.action_manager.get_term("joint_pos")
    if tuple(drive.target_names) != tuple(task.robot.joint_names):
        raise ValueError("The recovery controller requires native G1 actuator order")
    for name, value in saved.get("drive_parameters", {}).items():
        if not torch.equal(value.to(env.device).expand(env.num_envs, 29),
                           torch.as_tensor(getattr(drive, name), device=env.device).broadcast_to((env.num_envs, 29))):
            raise ValueError(f"The recovery checkpoint uses different G1 actuator {name}")
    representation = create_representation(
        "gencoord", 71, 29, env.step_dt, env.cfg.decimation,
        task.robot.data.default_joint_pos[0].clone(), actor_obs_mode="rep_state",
    ).to(env.device)
    model = SimpleNamespace(representation=representation, num_goals=670, num_actions=29)
    actor = build_actor(cfg, model, str(env.device))
    actor.load_state_dict(saved["actor"], strict=True)
    constrain_recovery_actor(actor)
    return RecoveryDeployment(env, actor).eval().requires_grad_(False)


def held_upright(states: torch.Tensor, *, consecutive_ticks: int = FPS // 2) -> torch.Tensor:
    """Evaluate physical standing for a sustained interval in a time-major trajectory."""
    if states.shape[-1] != 71 or states.shape[0] < consecutive_ticks or consecutive_ticks < 1:
        raise ValueError("Expected a complete time-major native GenCoord trajectory")
    flat = states.reshape(-1, 71)
    up = 1 - 2 * flat[:, 4:6].square().sum(dim=-1)
    upright = standing(flat[:, :3], up, flat[:, 36:39]).reshape(states.shape[:-1])
    return upright.unfold(0, consecutive_ticks, 1).all(-1).any(dim=0)

