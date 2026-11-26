"""StableMimic command, recovery curriculum, and observations on native mjlab."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians

import torch
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.managers import (
    CommandTerm, CommandTermCfg, ObservationGroupCfg, ObservationTermCfg,
    RewardTermCfg, TerminationTermCfg,
)
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp.rewards import self_collision_cost
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import (
    matrix_from_quat, quat_apply, quat_apply_inverse, quat_conjugate, quat_from_euler_xyz, quat_mul, yaw_quat,
)

from stablemimic.grounded_reset import GROUND_CLEARANCE, GroundedResetGeometry
from stablemimic.motions import FPS, MotionBank
from stablemimic.pelvis_assist import PelvisAssist


POLICY_JOINTS = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint",
    "right_shoulder_roll_joint", "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint",
    "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)
TRACKING, RECOVERY, TRANSITION = range(3)
ACTOR_FRAME, GATE_FRAME, CRITIC_FRAME = 221, 93, 357
HISTORY = 4
ACTION_CLIP = 100.0
TRANSITION_TICKS = round(1.5 * FPS)
RECOVERY_ERROR_TICKS = round(2.0 * FPS)
RECOVERY_TAIL_TIMEOUT_TICKS = round(4.0 * FPS)
RECOVERY_STAND_TICKS = round(0.40 * FPS)
RECOVERY_SUCCESS_REWARD = 100.0
KERNEL_MAX = 5.0
PPO_DISCOUNT = 0.99
PUSH_TICKS = round(0.20 * FPS)
PUSH_WARMUP_TICKS = round(0.75 * FPS)
PUSH_RECOVERY_TICKS = round(4.0 * FPS)
PUSH_FORCE_RANGE = (250.0, 700.0)


def standing(position: torch.Tensor, up: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return (position[:, 2] >= 0.64) & (up >= cos(radians(28))) & (velocity[:, 2].abs() < 0.35)


def falling(position: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (position[:, 2] < 0.50) | (up < 0.50)


def _up(quat: torch.Tensor) -> torch.Tensor:
    return 1.0 - 2.0 * quat[:, 1:3].square().sum(-1)


def _rise_potential(height: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    raised = ((height - 0.14) / 0.54).clamp(0, 1)
    return raised * (2.5 + 0.7 * up.clamp(0, 1))


def _body_relative(vec: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    return quat_apply_inverse(yaw[:, None, :].expand(-1, vec.shape[1], -1), vec)


def _kernel_terms(
    pos: torch.Tensor, quat: torch.Tensor, lin: torch.Tensor, ang: torch.Tensor,
    ref_pos: torch.Tensor, ref_quat: torch.Tensor, ref_lin: torch.Tensor, ref_ang: torch.Tensor,
    root_offset: torch.Tensor, recovery: torch.Tensor, differentiable: bool = False,
) -> tuple[torch.Tensor, ...]:
    """六项高斯相似度核：跟踪使用全局根位姿，起身使用高度与航向不变根姿态。"""
    position_error = pos[:, 0] - ref_pos[:, 0] - root_offset
    root_error = position_error[:, 2].square() + (~recovery) * position_error[:, :2].square().sum(-1)
    yaw = yaw_quat(quat[:, 0])
    ref_yaw = yaw_quat(ref_quat[:, 0])
    relative = _body_relative(pos - pos[:, :1], yaw)
    ref_relative = _body_relative(ref_pos - ref_pos[:, :1], ref_yaw)
    body_error = (relative - ref_relative).square().sum(-1).mean(-1)
    # 将参考刚体姿态对齐到当前机器人根航向，消除起身阶段不可观测的全局航向漂移
    yaw_delta = quat_mul(yaw, quat_conjugate(ref_yaw))
    aligned_ref_quat = quat_mul(yaw_delta[:, None, :].expand_as(ref_quat), ref_quat)
    root_ori_global = (quat[:, 0] * ref_quat[:, 0]).sum(-1).abs().clamp(0, 1)
    root_ori_aligned = (quat[:, 0] * aligned_ref_quat[:, 0]).sum(-1).abs().clamp(0, 1)
    root_ori = torch.where(recovery, root_ori_aligned, root_ori_global)
    body_ori = (quat * aligned_ref_quat).sum(-1).abs().clamp(0, 1)
    def angle_sq(dot: torch.Tensor):
        if differentiable:
            # acos(x)^2 has a finite derivative at x=1. Avoid acos's singular backward there.
            delta = 1 - dot
            near = 2 * delta + delta.square() / 3
            return 4 * torch.where(delta < 1e-4, near, dot.clamp_max(1 - 1e-4).acos().square())
        return 4 * dot.acos().square()
    root_angle_sq = angle_sq(root_ori)
    body_angle_sq = angle_sq(body_ori).mean(-1)
    lin_error = (_body_relative(lin, yaw) - _body_relative(ref_lin, ref_yaw)).square().sum(-1).mean(-1)
    ang_error = (_body_relative(ang, yaw) - _body_relative(ref_ang, ref_yaw)).square().sum(-1).mean(-1)
    return (
        0.5 * torch.exp(-root_error / 0.09), 0.5 * torch.exp(-root_angle_sq / 0.16),
        torch.exp(-body_error / 0.09), torch.exp(-body_angle_sq / 0.16),
        torch.exp(-lin_error), torch.exp(-ang_error / (3.14**2)),
    )


def _sum_kernel_terms(terms: tuple[torch.Tensor, ...]) -> torch.Tensor:
    root_position, root_orientation, body_position, body_orientation, linear_velocity, angular_velocity = terms
    return root_position + root_orientation + body_position + body_orientation + linear_velocity + angular_velocity


def _kernel(
    pos: torch.Tensor, quat: torch.Tensor, lin: torch.Tensor, ang: torch.Tensor,
    ref_pos: torch.Tensor, ref_quat: torch.Tensor, ref_lin: torch.Tensor, ref_ang: torch.Tensor,
    root_offset: torch.Tensor, recovery: torch.Tensor, differentiable: bool = False,
) -> torch.Tensor:
    return _sum_kernel_terms(_kernel_terms(pos, quat, lin, ang, ref_pos, ref_quat, ref_lin, ref_ang,
                                          root_offset, recovery, differentiable=differentiable))


def _tracking_regularizers(env: ManagerBasedRlEnv, robot) -> tuple[torch.Tensor, ...]:
    """Action-rate, joint-limit, power and self-collision deductions in reward units."""
    action_delta = env.action_manager.action - env.action_manager.prev_action
    q = robot.data.joint_pos
    lo, hi = robot.data.soft_joint_pos_limits.unbind(-1)
    joint_limit = ((lo - q).clamp_min(0) + (q - hi).clamp_min(0)).sum(-1)
    power = (robot.data.qfrc_actuator * robot.data.joint_vel).abs().mean(-1)
    collision = self_collision_cost(env, "self_collision")
    return 0.04 * action_delta.square().sum(-1), 4 * joint_limit, 0.007 * power, 0.25 * collision


def _regularized_tracking_reward(score: torch.Tensor, weight: torch.Tensor | float,
                                 deductions: tuple[torch.Tensor, ...]) -> torch.Tensor:
    action_rate, joint_limit, power, collision = deductions
    return weight * score - action_rate - joint_limit - power - collision


END_EFFECTOR_NAMES = (
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
)
TRACKING_HEIGHT_THRESHOLD_M = 0.25
TRACKING_GRAVITY_Z_THRESHOLD = 0.8


class PhaseBinSampler:
    """按约 1 秒相位分箱统计失败率，以 50/50 混合困难分箱与均匀采样。"""

    def __init__(self, eligible_mask: torch.Tensor, clip_ids: torch.Tensor, starts: torch.Tensor,
                 *, bin_size: int = FPS, ema_rate: float = 0.005, min_weight: float = 1e-3):
        self.device = eligible_mask.device
        self.bin_size = max(1, int(bin_size))
        self.ema_rate = float(ema_rate)
        self.min_weight = float(min_weight)
        self.eligible_frames = eligible_mask.nonzero().flatten()
        if len(self.eligible_frames) == 0:
            raise ValueError("PhaseBinSampler 需要至少一个有效采样帧")

        # 为每个有效帧分配全局相位分箱编号 (clip_id, local_frame // bin_size)
        local_offset = self.eligible_frames - starts[clip_ids[self.eligible_frames]]
        bin_key = clip_ids[self.eligible_frames] * 100000 + (local_offset // self.bin_size)
        unique_keys, inverse = torch.unique(bin_key, sorted=True, return_inverse=True)
        self.num_bins = len(unique_keys)
        self.frame_to_bin = torch.full((len(eligible_mask),), -1, dtype=torch.long, device=self.device)
        self.frame_to_bin[self.eligible_frames] = inverse

        # 预先按分箱排序有效帧，支持 O(1) 张量化分箱内随机抽帧
        order = torch.argsort(inverse)
        self.sorted_frames = self.eligible_frames[order]
        counts = torch.bincount(inverse, minlength=self.num_bins)
        self.bin_counts = counts
        self.bin_starts = torch.cumsum(counts, dim=0) - counts
        self.ema = torch.zeros(self.num_bins, dtype=torch.float32, device=self.device)
        self.pending = torch.zeros(self.num_bins, dtype=torch.float32, device=self.device)

    def record(self, frames: torch.Tensor, failed: torch.Tensor) -> None:
        if not failed.any():
            return
        bins = self.frame_to_bin[frames[failed]]
        valid = bins >= 0
        if valid.any():
            self.pending.index_add_(0, bins[valid], torch.ones(int(valid.sum()), device=self.device))

    def advance(self) -> None:
        self.ema.mul_(1.0 - self.ema_rate).add_(self.pending, alpha=self.ema_rate)
        self.pending.zero_()

    def sample(self, count: int, *, hard_fraction: float = 0.5) -> torch.Tensor:
        uniform = self.eligible_frames[torch.randint(len(self.eligible_frames), (count,), device=self.device)]
        if hard_fraction <= 0.0 or not (self.ema > 0).any():
            return uniform
        weights = self.ema + self.min_weight
        chosen_bins = torch.multinomial(weights, count, replacement=True)
        offsets = (torch.rand(count, device=self.device) * self.bin_counts[chosen_bins]).long()
        offsets = offsets.minimum(self.bin_counts[chosen_bins] - 1)
        hard = self.sorted_frames[self.bin_starts[chosen_bins] + offsets]
        if hard_fraction >= 1.0:
            return hard
        return torch.where(torch.rand(count, device=self.device) < hard_fraction, hard, uniform)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"ema": self.ema.detach().cpu()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        saved = state["ema"]
        if saved.shape != self.ema.shape or not torch.isfinite(saved).all() or (saved < 0).any():
            raise ValueError("PhaseBinSampler 状态与当前动作库不匹配")
        self.ema.copy_(saved.to(self.device))


@dataclass(kw_only=True)
class StableReferenceCfg(CommandTermCfg):
    tracking_files: tuple[str, ...]
    recovery_files: tuple[str, ...]
    body_names: tuple[str, ...]
    mode: str = "joint"
    variant: str = "stable"
    evaluation: bool = False
    live_falls: bool = False
    push_curriculum: bool = False
    grounded_resets: bool = False
    reverse_curriculum: bool = False
    stationary_recovery_tail: bool = False
    pelvis_assist: bool = False
    noise: bool = True
    compile_rewards: bool = False
    matched_tracking: bool = False
    strict_tracking_termination: bool = True
    sampling_groups: tuple[int, ...] = ()
    tracking_sample_fraction: float = 0.70

    def build(self, env: ManagerBasedRlEnv) -> StableReference:
        return StableReference(self, env)


class StableReference(CommandTerm):
    cfg: StableReferenceCfg

    def __init__(self, cfg: StableReferenceCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        names = self.robot.joint_names
        self.to_policy = torch.tensor([names.index(name) for name in POLICY_JOINTS], device=self.device)
        self.to_robot = self.to_policy.argsort()
        body_rows = self.robot.find_bodies(cfg.body_names, preserve_order=True)[0]
        self.body_rows = torch.tensor(body_rows, device=self.device)
        self.torso = cfg.body_names.index("torso_link")
        self.end_effectors = torch.tensor(
            [cfg.body_names.index(name) for name in END_EFFECTOR_NAMES], device=self.device
        )
        fk = ForwardKinematics(env.sim.mj_model, self.robot.indexing.body_ids,
                               self.robot.indexing.joint_q_adr, self.body_rows)
        self.reset_clearance = None
        if cfg.grounded_resets and cfg.mode != "tracking":
            geometry = GroundedResetGeometry(env.sim.mj_model, self.robot.indexing.body_ids,
                                             self.robot.indexing.joint_q_adr, self.device)
            self.reset_clearance = geometry.lowest
            if torch.device(self.device).type == "cuda":
                self.reset_clearance = torch.compile(geometry.lowest, fullgraph=True, dynamic=True)
        self.tracking = MotionBank(list(cfg.tracking_files), fk, self.device)
        self.clip_weights = None
        if cfg.sampling_groups:
            groups = torch.tensor(cfg.sampling_groups, device=self.device, dtype=torch.long)
            if len(groups) != len(self.tracking.names) or set(cfg.sampling_groups) != {0, 1, 2}:
                raise ValueError("Expected dance, walk and run groups for every training clip")
            group_weights = torch.tensor((0.50, 0.25, 0.25), device=self.device)
            self.clip_weights = group_weights[groups] / groups.bincount()[groups]
        self.tracking_sampler: PhaseBinSampler | None = None
        if not cfg.evaluation and self.clip_weights is None:
            frame = torch.arange(self.tracking.num_frames, device=self.device)
            clip = self.tracking.clip_id
            track_eligible = frame < (self.tracking.ends[clip] - 1)
            if track_eligible.any():
                self.tracking_sampler = PhaseBinSampler(track_eligible, clip, self.tracking.starts)
        needs_recovery = not cfg.evaluation or cfg.mode != "tracking"
        self.recovery = MotionBank(list(cfg.recovery_files), fk, self.device) if needs_recovery else None
        self.track_frame = self._long()
        self.eval_start_offsets: torch.Tensor | None = None
        self.eval_clip_ids: torch.Tensor | None = None
        self.track_start = self._long()
        self.track_end = self.tracking.ends[0].repeat(self.num_envs) - 1
        self.rec_frame = self._long()
        self.rec_start = self._long()
        self.rec_end = self._long()
        self.stage = self._long()
        self.transition_tick = self._long()
        self.stable_ticks = self._long()
        self.error_ticks = self._long()
        self.rec_tail_ticks = self._long()
        self.xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.rec_xy = torch.zeros_like(self.xy)
        self.late_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.eval_fallen = torch.zeros_like(self.late_reset)
        self.alignment_events = self._long()
        self.reward = torch.zeros(self.num_envs, device=self.device)
        self.recovery_potential = torch.zeros_like(self.reward)
        self.pelvis_assist = None
        if cfg.pelvis_assist:
            model = env.sim.mj_model
            robot_mass = float(model.body_subtreemass[self.robot.indexing.root_body_id])
            self.pelvis_assist = PelvisAssist(self.num_envs, robot_mass, abs(float(model.opt.gravity[2])), self.device)
            self.pelvis_body = self.body_rows[:1]
        if cfg.push_curriculum:
            self.push_delay = self._long()
            self.push_remaining = self._long()
            self.push_force = torch.zeros((self.num_envs, 1, 3), device=self.device)
            self.push_torque = torch.zeros_like(self.push_force)
            self.push_body = self.body_rows[self.torso].reshape(1)
            self.rec_rotation = torch.zeros((self.num_envs, 4), device=self.device)
            self.rec_rotation[:, 0] = 1.0
        self.curriculum = None
        self.recovery_sampler: PhaseBinSampler | None = None
        if self.recovery is None:
            self.ground_refs = self.rec_start[:0]
            self.failure_count = self.reward[:0]
            self.recovery_frames = self.ground_refs
        else:
            self.ground_refs = self.recovery.bottoms
            if ((self.ground_refs < self.recovery.starts) | (self.ground_refs >= self.recovery.ends)).any():
                raise ValueError("Recovery clips need a valid fallen_frame")
            eligible = self._eligible_frames()
            self.failure_count = eligible.float()
            self.recovery_frames = eligible.nonzero().flatten()
            if not cfg.evaluation and cfg.mode != "static":
                if not len(self.recovery_frames):
                    raise ValueError("Recovery clips need at least one eligible reset frame")
                self.recovery_sampler = PhaseBinSampler(eligible, self.recovery.clip_id, self.recovery.starts)
            if cfg.reverse_curriculum:
                from stablemimic.curriculum import ReverseCurriculum

                state = self.recovery.states
                reference_standing = standing(state[:, :3], _up(state[:, 3:7]), state[:, 7:10])
                self.curriculum = ReverseCurriculum(self.recovery, eligible, reference_standing, self.num_envs)
        self.reset_noise = torch.tensor([0.05, 0.05, 0.01, 0.1, 0.1, 0.2,
                                         0.5, 0.5, 0.2, 0.52, 0.52, 0.78], device=self.device)
        widths = {"actor": ACTOR_FRAME, "gate": GATE_FRAME}
        if not cfg.evaluation:
            widths.update(critic=CRITIC_FRAME, routing=2)
        self.frames = {name: torch.zeros((self.num_envs, width), device=self.device) for name, width in widths.items()}
        self.metrics.update({name: torch.zeros_like(self.reward) for name in
                             ("tracking_similarity", "recovery_similarity", "terminal_similarity", "standing", "transition")})
        self.kernel = torch.compile(_kernel, fullgraph=True) if cfg.compile_rewards and not cfg.evaluation else _kernel

    def _long(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _eligible_frames(self) -> torch.Tensor:
        assert self.recovery is not None
        frame = torch.arange(self.recovery.num_frames, device=self.device)
        clip = self.recovery.clip_id
        return (frame >= self.recovery.bottoms[clip] - 6) & (frame < self.recovery.ends[clip] - 7)

    @property
    def command(self) -> torch.Tensor:
        return self.frames["actor"][:, :58]

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, ids: torch.Tensor) -> None:
        count = len(ids)
        if self.cfg.evaluation:
            track_clip = ids % len(self.tracking.names) if self.eval_clip_ids is None else self.eval_clip_ids[ids]
            self.track_frame[ids] = self.tracking.starts[track_clip]
            if self.eval_start_offsets is not None:
                self.track_frame[ids] += self.eval_start_offsets[ids]
        elif self.clip_weights is not None:
            track_clip = torch.multinomial(self.clip_weights, count, replacement=True)
            lengths = self.tracking.ends[track_clip] - self.tracking.starts[track_clip]
            span = ((lengths * self.cfg.tracking_sample_fraction).long() - self._env.max_episode_length - 1).clamp_min(1)
            self.track_frame[ids] = self.tracking.starts[track_clip] + self._tracking_reset_offset(track_clip, span)
        elif self.tracking_sampler is not None:
            self.track_frame[ids] = self.tracking_sampler.sample(count, hard_fraction=0.5)
            track_clip = self.tracking.clip_id[self.track_frame[ids]]
        else:
            self.track_frame[ids] = torch.randint(max(1, self.tracking.num_frames - 1), (count,), device=self.device)
            track_clip = self.tracking.clip_id[self.track_frame[ids]]
        self.track_start[ids] = self.tracking.starts[track_clip]
        self.track_end[ids] = self.tracking.ends[track_clip] - 1
        latest_start = torch.maximum(self.track_start[ids], self.track_end[ids] - 1)
        self.track_frame[ids] = self.track_frame[ids].clamp(self.track_start[ids], latest_start)

        track = self.tracking.states[self.track_frame[ids]]
        if self.recovery is None:
            take_recovery = torch.zeros(count, dtype=torch.bool, device=self.device)
            actual = track.clone()
        else:
            self._sample_recovery_frames(ids)
            take_recovery = torch.full((count,), self.cfg.mode in ("recovery", "static"), device=self.device)
            if self.cfg.mode == "joint":
                take_recovery = torch.rand(count, device=self.device) < 0.5
            actual = torch.where(take_recovery[:, None], self.recovery.states[self.rec_frame[ids]], track)
        if self.cfg.mode == "static":
            actual[:, 7:13] = 0
            actual[:, 42:] = 0
        root_offset = self._env.scene.env_origins[ids]
        actual[:, :3] += root_offset
        self.xy[ids] = actual[:, :2] - track[:, :2]
        self.rec_xy[ids] = root_offset[:, :2]
        self.stage[ids] = take_recovery.long() if not self.cfg.evaluation else TRACKING
        self.transition_tick[ids] = self.stable_ticks[ids] = self.error_ticks[ids] = self.rec_tail_ticks[ids] = 0
        self.eval_fallen[ids] = False
        self.alignment_events[ids] = 0
        if self.cfg.push_curriculum:
            self._sample_push(ids)
        if self.cfg.noise:
            perturb = (torch.rand((count, 12), device=self.device) * 2 - 1) * self.reset_noise
            actual[:, :3] += perturb[:, :3]
            root_delta = quat_from_euler_xyz(*perturb[:, 3:6].unbind(-1))
            actual[:, 3:7] = quat_mul(root_delta, actual[:, 3:7])
            actual[:, 7:13] += perturb[:, 6:12]
            actual[:, 13:42] += torch.rand_like(actual[:, 13:42]) * 0.20 - 0.10
        lo, hi = self.robot.data.soft_joint_pos_limits[ids].unbind(-1)
        reset_joints = actual[:, 13:42].clamp(lo, hi)
        if self.reset_clearance is not None:
            minimum_z = self.reset_clearance(actual[:, :3], actual[:, 3:7], reset_joints)
            lift = (root_offset[:, 2] + GROUND_CLEARANCE - minimum_z).clamp_min(0.0)
            actual[:, 2] += torch.where(take_recovery, lift, 0.0)
        height = actual[:, 2] - root_offset[:, 2]
        up = _up(actual[:, 3:7])
        if self.pelvis_assist is not None:
            assert self.recovery is not None
            initially_standing = standing(actual[:, :3] - root_offset, up, actual[:, 7:10])
            self.pelvis_assist.begin(ids, take_recovery & ~initially_standing, actual[:, 3:7],
                                     self.recovery.states[self.rec_frame[ids], 3:7])
        if self.curriculum is not None:
            from stablemimic.curriculum import resettable_pose

            self.curriculum.begin(ids, self.rec_frame[ids],
                                  take_recovery & resettable_pose(height, up))
        self.late_reset[ids] = take_recovery & (height >= 0.8 * track[:, 2])
        self.recovery_potential[ids] = _rise_potential(height, up)
        self.robot.write_root_state_to_sim(actual[:, :13], env_ids=ids)
        self.robot.write_joint_state_to_sim(reset_joints, actual[:, 42:], env_ids=ids)
        self.robot.reset(env_ids=ids)

    def _sample_recovery_frames(self, ids: torch.Tensor) -> None:
        assert self.recovery is not None
        count = len(ids)
        if self.cfg.evaluation or self.cfg.mode == "static":
            self.rec_frame[ids] = self.ground_refs[ids % len(self.recovery.names)]
        elif self.curriculum is not None:
            self.rec_frame[ids] = self.curriculum.sample(count, self.failure_count)
        else:
            if self.recovery_sampler is not None:
                sample = self.recovery_sampler.sample(count, hard_fraction=0.5)
            else:
                frames = self.recovery_frames
                uniform = frames[torch.randint(len(frames), (count,), device=self.device)]
                hard = frames[torch.multinomial(self.failure_count[frames], count, replacement=True)]
                sample = torch.where(torch.rand(count, device=self.device) < 0.5, hard, uniform)
            if self.cfg.variant == "stable":
                bottom = self.ground_refs[torch.randint(len(self.ground_refs), (count,), device=self.device)]
                sample = torch.where(torch.rand(count, device=self.device) < 0.35, bottom, sample)
            self.rec_frame[ids] = sample
        self.rec_start[ids] = self.rec_frame[ids]
        self.rec_end[ids] = self.recovery.ends[self.recovery.clip_id[self.rec_frame[ids]]] - 1

    def _sample_push(self, ids: torch.Tensor) -> None:
        horizon = self._env.max_episode_length
        clip_ticks = self.track_end[ids] - self.track_frame[ids]
        available = torch.where(self.track_end[ids] > self.track_start[ids], clip_ticks, horizon)
        latest_start = available.clamp_max(horizon) - PUSH_TICKS - PUSH_RECOVERY_TICKS
        samples = torch.rand((len(ids), 3), device=self.device)
        time, azimuth, strength = samples.unbind(-1)
        start_range = (latest_start - PUSH_WARMUP_TICKS + 1).clamp_min(1)
        delay = PUSH_WARMUP_TICKS + (time * start_range).long()
        self.push_delay[ids] = torch.where(latest_start >= PUSH_WARMUP_TICKS, delay, -1)
        self.push_remaining[ids] = 0
        angle = azimuth * (2.0 * torch.pi)
        low, high = PUSH_FORCE_RANGE
        magnitude = low + (high - low) * strength
        self.push_force[ids, 0, 0] = magnitude * angle.cos()
        self.push_force[ids, 0, 1] = magnitude * angle.sin()
        self.rec_rotation[ids] = self.rec_rotation.new_tensor([1.0, 0.0, 0.0, 0.0])

    def apply_training_push(self) -> None:
        """Write the torso wrench for the upcoming control interval."""
        counting = (self.stage == TRACKING) & (self.push_delay >= 0)
        required = PUSH_TICKS + PUSH_RECOVERY_TICKS
        clip_has_time = (self.track_end == self.track_start) | (self.track_end - self.track_frame >= required)
        episode_has_time = self._env.episode_length_buf + required <= self._env.max_episode_length
        start = counting & (self.push_delay == 0) & clip_has_time & episode_has_time
        self.push_delay -= counting.long()
        self.push_remaining = torch.where(start, PUSH_TICKS, self.push_remaining)
        force = torch.where(self.push_remaining[:, None, None] > 0, self.push_force, 0.0)
        self.robot.write_external_wrench_to_sim(force, self.push_torque, body_ids=self.push_body)
        self.push_remaining.sub_(1).clamp_min_(0)

    def apply_pelvis_assistance(self) -> None:
        assert self.pelvis_assist is not None and self.recovery is not None
        data = self.robot.data
        height = data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
        force, torque = self.pelvis_assist.wrench(
            self.stage == RECOVERY, self.rec_end - self.rec_frame, height, data.root_link_quat_w,
            data.root_link_lin_vel_w, data.root_link_ang_vel_w, self.recovery.states[self.rec_frame],
        )
        self.robot.write_external_wrench_to_sim(force[:, None], torque[:, None], body_ids=self.pelvis_body)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        pose = self.robot.data.root_link_quat_w[ids]
        gravity = self.robot.data.projected_gravity_b[ids]
        ang = quat_apply_inverse(pose, self.robot.data.root_link_ang_vel_w[ids])
        linear = quat_apply_inverse(pose, self.robot.data.root_com_lin_vel_w[ids])
        q = self.robot.data.joint_pos[ids][:, self.to_policy]
        q0 = self.robot.data.default_joint_pos[ids][:, self.to_policy]
        dq = self.robot.data.joint_vel[ids][:, self.to_policy]
        last = self._env.action_manager.action[ids][:, self.to_policy]
        clean_gate = torch.cat((ang, gravity, q - q0, dq, last), dim=-1)
        gate = clean_gate
        if self.cfg.noise:
            scale = torch.cat((torch.full_like(ang, 0.12), torch.full_like(gravity, 0.035),
                               torch.full_like(q, 0.008), torch.full_like(dq, 0.35), torch.zeros_like(last)), dim=-1)
            measured_q = self.robot.data.joint_pos_biased[ids][:, self.to_policy]
            gate = torch.cat((ang, gravity, measured_q - q0, dq, last), dim=-1)
            gate = gate + (2 * torch.rand_like(gate) - 1) * scale

        frame = self.track_frame[ids]
        track = self.tracking.states[frame]
        target = self.tracking.body[0][frame, self.torso].clone()
        target[:, :2] += self.xy[ids]
        target[:, 2] += self._env.scene.env_origins[ids, 2]
        cur_pos = self.robot.data.body_link_pos_w[ids][:, self.body_rows[self.torso]]
        cur_quat = self.robot.data.body_link_quat_w[ids][:, self.body_rows[self.torso]]
        inverse = cur_quat * cur_quat.new_tensor([1, -1, -1, -1])
        relative_ori = quat_mul(inverse, self.tracking.body[1][frame, self.torso])
        torso_ori = matrix_from_quat(relative_ori)[..., :2].flatten(1)
        command = torch.cat((track[:, 13:42][:, self.to_policy], track[:, 42:][:, self.to_policy],
                             quat_apply_inverse(cur_quat, target - cur_pos), torso_ori), dim=-1)
        masked_recovery = command.new_zeros((len(q), 58))
        actor = torch.cat((command, linear, gate, masked_recovery), dim=-1)
        self.frames["actor"][ids] = actor
        self.frames["gate"][ids] = gate
        if self.cfg.evaluation:
            return

        assert self.recovery is not None
        rec_frame = self.rec_frame[ids]
        getup_state = self.recovery.states[rec_frame]
        if self.cfg.stationary_recovery_tail:
            held = rec_frame == self.rec_end[ids]
            getup_state[:, 7:13] = torch.where(held[:, None], 0.0, getup_state[:, 7:13])
        hidden = torch.cat((getup_state[:, :42], getup_state[:, 9:10]), dim=-1)
        phase = self.stage[ids]
        rec = phase == RECOVERY
        if self.cfg.push_curriculum:
            rotation = self.rec_rotation[ids]
            hidden[:, :3] = quat_apply(rotation, hidden[:, :3])
            hidden[:, 3:7] = quat_mul(rotation, hidden[:, 3:7])
        hidden[:, :2] += self.rec_xy[ids] - self._env.scene.env_origins[ids, :2]
        hidden = torch.where(rec[:, None], hidden, 0.0)
        self.frames["critic"][ids] = torch.cat((actor, clean_gate, hidden), dim=-1)
        # 门控平滑释放：RECOVERY 连续站稳阶段从 1.0 平滑降至 0.5，进入 TRANSITION 后从 0.5 平滑降至 0.0
        stand_progress = (self.stable_ticks[ids] / RECOVERY_STAND_TICKS).clamp(0, 1)
        stand_smooth = stand_progress.square() * (3 - 2 * stand_progress)
        rec_gate = torch.where(rec & ~self.late_reset[ids], 1.0 - 0.5 * stand_smooth, 0.0)
        blend = (self.transition_tick[ids] / TRANSITION_TICKS).clamp(0, 1)
        smooth = blend.square() * (3 - 2 * blend)
        recovery_weight = torch.where((phase == TRANSITION) & ~self.late_reset[ids], 0.5 * (1 - smooth), rec_gate)
        self.frames["routing"][ids] = torch.stack((1 - recovery_weight, recovery_weight), dim=-1)
        if env_ids is None:
            if self.tracking_sampler is not None:
                self.tracking_sampler.advance()
            if self.recovery_sampler is not None:
                self.recovery_sampler.advance()

    def advance_targets(self) -> None:
        self.track_frame = torch.minimum(self.track_frame + 1, self.track_end)
        if not self.cfg.evaluation:
            self.rec_frame = torch.minimum(self.rec_frame + (self.stage == RECOVERY), self.rec_end)

    def _align(self, mask: torch.Tensor, position: torch.Tensor) -> None:
        target_xy = self.tracking.states[self.track_frame, :2]
        self.xy.copy_(torch.where(mask[:, None], position[:, :2] - target_xy, self.xy))
        self.alignment_events += mask

    def _recovery_bodies(self, frames: torch.Tensor) -> tuple[torch.Tensor, ...]:
        assert self.recovery is not None
        pos, quat, lin, ang = (body[frames] for body in self.recovery.body)
        if self.cfg.stationary_recovery_tail:
            held = (frames == self.rec_end)[:, None, None]
            lin = torch.where(held, 0.0, lin)
            ang = torch.where(held, 0.0, ang)
        if self.cfg.push_curriculum:
            rotation = self.rec_rotation[:, None, :].expand_as(quat)
            pos = quat_apply(rotation, pos)
            quat = quat_mul(rotation, quat)
            lin = quat_apply(rotation, lin)
            ang = quat_apply(rotation, ang)
        return pos, quat, lin, ang

    def _tracking_reset_offset(self, clip: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
        return (torch.rand(len(clip), device=self.device) * span).long()

    def _matched_tracking_failure(self, fell: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor,
                                  target_pos: torch.Tensor, target_quat: torch.Tensor,
                                  origins: torch.Tensor) -> torch.Tensor:
        commanded = self.tracking.states[self.track_frame]
        return fell & ~falling(commanded[:, :3], _up(commanded[:, 3:7]))

    def score_step(self) -> torch.Tensor:
        pos = self.robot.data.body_link_pos_w[:, self.body_rows]
        quat = self.robot.data.body_link_quat_w[:, self.body_rows]
        lin = self.robot.data.body_link_lin_vel_w[:, self.body_rows]
        ang = self.robot.data.body_link_ang_vel_w[:, self.body_rows]
        origins = self._env.scene.env_origins
        root = pos[:, 0] - origins
        up = _up(quat[:, 0])
        upright = standing(root, up, lin[:, 0])
        fell = falling(root, up)
        if self.cfg.evaluation:
            self.eval_fallen |= fell
            self.stable_ticks = torch.where(upright & self.eval_fallen, self.stable_ticks + 1, 0)
            ready = self.stable_ticks >= round(0.25 * FPS)
            self._align(ready, pos[:, 0])
            self.eval_fallen &= ~ready
            return torch.zeros_like(fell)

        assert self.recovery is not None
        rec = self.stage == RECOVERY
        transition = self.stage == TRANSITION
        targets = [torch.where(rec[:, None, None], recovery, tracking[self.track_frame])
                   for tracking, recovery in zip(self.tracking.body, self._recovery_bodies(self.rec_frame), strict=True)]
        offset = torch.cat((torch.where(rec[:, None], self.rec_xy, self.xy), origins[:, 2:]), dim=-1)
        score = self.kernel(pos, quat, lin, ang, *targets, offset, rec)
        if self.cfg.matched_tracking:
            self.reward = score
            at_end = self.track_frame >= self.track_end
            return at_end | self._matched_tracking_failure(fell, pos, quat, targets[0], targets[1], origins)
        terminal = self.kernel(pos, quat, lin, ang, *self._recovery_bodies(self.rec_end), offset,
                               torch.ones_like(rec)) / KERNEL_MAX
        height_error = (root[:, 2] - targets[0][:, 0, 2]).abs()
        tilt_error = (up - _up(targets[1][:, 0])).abs()
        recovery_error = (height_error > 0.25) | (tilt_error > 0.8) | (score < 0.25 * KERNEL_MAX)
        self.error_ticks = torch.where(rec & recovery_error, self.error_ticks + 1, 0)
        at_rec_end = rec & (self.rec_frame >= self.rec_end)
        self.rec_tail_ticks = torch.where(at_rec_end, self.rec_tail_ticks + 1, 0)
        self.late_reset &= ~fell
        standing_unassisted = upright if self.pelvis_assist is None else upright & ~self.pelvis_assist.applied
        self.stable_ticks = torch.where(rec & standing_unassisted, self.stable_ticks + 1, 0)
        ready = rec & (self.stable_ticks >= RECOVERY_STAND_TICKS)
        if self.cfg.variant == "paper":
            # 站稳 0.4s 且满足终末相似度或已到达起身参考末端时立即切入过渡
            ready &= (terminal >= 0.60) | at_rec_end
        rec_failed = rec & ~ready & (
            (self.error_ticks >= RECOVERY_ERROR_TICKS) | (self.rec_tail_ticks >= RECOVERY_TAIL_TIMEOUT_TICKS)
        )
        self.failure_count.index_add_(0, self.rec_start, rec_failed.float())
        if self.recovery_sampler is not None:
            self.recovery_sampler.record(self.rec_start, rec_failed)
        if self.curriculum is not None:
            timed_out = rec & mdp.time_out(self._env) & ~ready
            self.curriculum.record(succeeded=ready, failed=rec_failed | timed_out)
        blend = (self.transition_tick / TRANSITION_TICKS).clamp(0, 1)
        blend = blend.square() * (3 - 2 * blend)
        # 激励相容权重：起身过程中用 2.5×；到达 rec_end 末端后未站直降至 0.25×、已站直或 late_reset 降至 1.0×，
        # TRANSITION 期间从 0.5 平滑升至 1.0，彻底消除跪地/半蹲刷分与切出价值悬崖
        rec_weight = torch.where(
            self.late_reset,
            1.0,
            torch.where(at_rec_end, torch.where(standing_unassisted, 1.0, 0.25), 2.5),
        )
        trans_weight = 0.5 + 0.5 * blend
        weight = torch.where(rec, rec_weight, torch.where(transition, trans_weight, 1.0))
        deductions = _tracking_regularizers(self._env, self.robot)
        reward = _regularized_tracking_reward(score, weight, deductions)
        if self.cfg.variant == "stable":
            # Match the tracking reward ceiling and shape rise progress with a discounted potential.
            potential = _rise_potential(root[:, 2], up)
            next_potential = torch.where(ready | rec_failed, 0.0, potential)
            reward += rec * (PPO_DISCOUNT * next_potential - self.recovery_potential - 1.5 * KERNEL_MAX)
            self.recovery_potential.copy_(potential)
        self.reward = reward + ready * RECOVERY_SUCCESS_REWARD

        self._align(ready, pos[:, 0])
        self.transition_tick = torch.where(ready, 0, self.transition_tick + transition)
        finished = transition & (self.transition_tick >= TRANSITION_TICKS)
        self.stage = torch.where(ready, TRANSITION, torch.where(finished, TRACKING, self.stage))
        track = self.tracking.states[self.track_frame]
        commanded_fall = falling(track[:, :3], _up(track[:, 3:7]))
        fell_non_commanded = ~rec & fell & ~commanded_fall
        tracking_phase = ~rec & ~transition
        tracking_deviation = torch.zeros_like(fell)
        if self.cfg.strict_tracking_termination:
            track_body_pos = self.tracking.body[0][self.track_frame] + origins[:, None, :]
            track_body_quat = self.tracking.body[1][self.track_frame]
            z_err = (pos[..., 2] - track_body_pos[..., 2]).abs()
            anchor_height_bad = z_err[:, self.torso] > TRACKING_HEIGHT_THRESHOLD_M
            ref_grav_z = quat_apply_inverse(track_body_quat[:, self.torso], self.robot.data.gravity_vec_w)[:, 2]
            rob_grav_z = quat_apply_inverse(quat[:, self.torso], self.robot.data.gravity_vec_w)[:, 2]
            anchor_ori_bad = (ref_grav_z - rob_grav_z).abs() > TRACKING_GRAVITY_Z_THRESHOLD
            ee_height_bad = (z_err[:, self.end_effectors] > TRACKING_HEIGHT_THRESHOLD_M).any(dim=1)
            tracking_deviation = tracking_phase & (anchor_height_bad | anchor_ori_bad | ee_height_bad)
        tracking_bad = fell_non_commanded | tracking_deviation
        terminate_tracking = tracking_deviation if self.cfg.live_falls else tracking_bad
        if self.tracking_sampler is not None:
            self.tracking_sampler.record(self.track_frame, terminate_tracking)
        at_end = (self.track_end > self.track_start) & (self.track_frame >= self.track_end) & (self.stage == TRACKING)
        if self.pelvis_assist is not None:
            self.pelvis_assist.observe(upright, rec_failed | tracking_bad | at_end | mdp.time_out(self._env))
        if self.cfg.live_falls:
            self._start_fall_recovery(fell_non_commanded, root, quat[:, 0])
            at_end &= ~fell_non_commanded
        self.metrics["terminal_similarity"].copy_(torch.where(rec, terminal, self.metrics["terminal_similarity"]))
        self.metrics["tracking_similarity"].copy_(torch.where(~rec, score / KERNEL_MAX, self.metrics["tracking_similarity"]))
        self.metrics["recovery_similarity"].copy_(torch.where(rec, score / KERNEL_MAX, self.metrics["recovery_similarity"]))
        self.metrics["standing"] += (rec & upright).float() / FPS
        self.metrics["transition"] += ready.float()
        return rec_failed | at_end | terminate_tracking

    def _start_fall_recovery(self, mask: torch.Tensor, root: torch.Tensor, orientation: torch.Tensor) -> None:
        assert self.recovery is not None
        ids = mask.nonzero().flatten()
        if not len(ids):
            return
        snapshots = self.recovery.states[self.ground_refs]
        q = self.robot.data.joint_pos[ids]
        base = self.robot.data.projected_gravity_b[ids]
        gravity = snapshots.new_tensor([0.0, 0.0, -1.0]).expand(len(snapshots), -1)
        ref_gravity = quat_apply_inverse(snapshots[:, 3:7], gravity)
        mismatch = (q[:, None] - snapshots[:, 13:42]).square().mean(-1)
        mismatch += (base[:, None] - ref_gravity).square().sum(-1)
        mismatch += 4 * (root[ids, None, 2] - snapshots[:, 2]).square()
        clip = mismatch.argmin(-1)
        self.rec_frame[ids] = self.ground_refs[clip]
        self.rec_start[ids] = self.rec_frame[ids]
        self.rec_end[ids] = self.recovery.ends[clip] - 1
        if self.pelvis_assist is not None:
            self.pelvis_assist.begin(ids, torch.ones_like(ids, dtype=torch.bool), orientation[ids], snapshots[clip, 3:7])
        reference_position = snapshots[clip, :3]
        if self.cfg.push_curriculum:
            # Extract the yaw of the relative rotation so this also works with the pelvis on its side.
            relative = quat_mul(orientation[ids], quat_conjugate(snapshots[clip, 3:7]))
            rotation = yaw_quat(relative)
            self.rec_rotation[ids] = rotation
            reference_position = quat_apply(rotation, reference_position)
        self.rec_xy[ids] = self.robot.data.root_link_pos_w[ids, :2] - reference_position[:, :2]
        self.stage[ids] = RECOVERY
        self.late_reset[ids] = False
        self.transition_tick[ids] = self.stable_ticks[ids] = self.error_ticks[ids] = self.rec_tail_ticks[ids] = 0


def reference(env: ManagerBasedRlEnv) -> StableReference:
    return env.command_manager.get_term("stable_motion")


def _observe(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
    return reference(env).frames[name]


def _finish_step(env: ManagerBasedRlEnv) -> torch.Tensor:
    return reference(env).score_step()


def _reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    return reference(env).reward


class StableMimicEnv(ManagerBasedRlEnv):
    def step(self, action: torch.Tensor):
        command = reference(self)
        if command.cfg.push_curriculum:
            command.apply_training_push()
        command.advance_targets()
        if command.pelvis_assist is not None:
            command.apply_pelvis_assistance()
        bounded_action = action.to(self.device)[:, command.to_robot].clamp(-ACTION_CLIP, ACTION_CLIP)
        return super().step(bounded_action)


def _push_tracking_only(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                        velocity_range: dict[str, tuple[float, float]]) -> None:
    """仅对处于 TRACKING 阶段的环境施加随机速度扰动，避免干扰 RECOVERY 起身学习。"""
    command = reference(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    tracking_ids = env_ids[command.stage[env_ids] == TRACKING]
    if len(tracking_ids) > 0:
        mdp.push_by_setting_velocity(env, tracking_ids, velocity_range=velocity_range)


def make_env(tracking_files: list[str], recovery_files: list[str], *, num_envs: int, device: str,
             seed: int, mode: str = "joint", variant: str = "stable", evaluation: bool = False,
             live_falls: bool = False, compile_rewards: bool = False, push_curriculum: bool = False,
             grounded_resets: bool = False, reverse_curriculum: bool = False,
             stationary_recovery_tail: bool = False, pelvis_assist: bool = False,
             matched_tracking: bool = False, strict_tracking_termination: bool = True,
             sampling_groups: tuple[int, ...] = (),
             tracking_episode_steps: int = 72, tracking_sample_fraction: float = 0.70,
             reference_cfg_class: type[StableReferenceCfg] = StableReferenceCfg):
    if tracking_episode_steps <= 0 or not 0 < tracking_sample_fraction <= 1:
        raise ValueError("Invalid tracking episode length or reference fraction")
    if matched_tracking and (mode != "tracking" or evaluation or live_falls or push_curriculum):
        raise ValueError("Matched tracking requires ordinary tracking resets and the nominal simulator")
    if reverse_curriculum and (evaluation or mode not in ("joint", "recovery")):
        raise ValueError("Reverse curriculum requires recovery resets during training")
    if evaluation and (grounded_resets or push_curriculum or pelvis_assist):
        raise ValueError("Grounded resets, push curriculum and pelvis assistance require a training environment")
    cfg = unitree_g1_flat_tracking_env_cfg()
    body_names = cfg.commands["motion"].body_names
    cfg.commands = {"stable_motion": reference_cfg_class(
        tracking_files=tuple(tracking_files), recovery_files=tuple(recovery_files), body_names=body_names,
        mode=mode, variant=variant, evaluation=evaluation, live_falls=live_falls or push_curriculum,
        push_curriculum=push_curriculum, grounded_resets=grounded_resets, reverse_curriculum=reverse_curriculum,
        stationary_recovery_tail=stationary_recovery_tail, pelvis_assist=pelvis_assist,
        noise=not (evaluation or matched_tracking), compile_rewards=compile_rewards,
        matched_tracking=matched_tracking, strict_tracking_termination=strict_tracking_termination,
        sampling_groups=sampling_groups, tracking_sample_fraction=tracking_sample_fraction,
        resampling_time_range=(1.0e8, 1.0e8), debug_vis=False,
    )}
    policy_groups = ("actor", "gate")
    observation_groups = policy_groups if evaluation else (*policy_groups, "critic", "routing")
    cfg.observations = {
        name: ObservationGroupCfg(terms={"frame": ObservationTermCfg(func=_observe, params={"name": name})},
                                  concatenate_terms=True, history_length=HISTORY if name != "routing" else None)
        for name in observation_groups
    }
    cfg.rewards = {"stable_mimic": RewardTermCfg(func=_reward, weight=1.0)}
    cfg.terminations = {"stable_mimic": TerminationTermCfg(func=_finish_step)}
    if not evaluation:
        cfg.terminations["time_out"] = TerminationTermCfg(func=mdp.time_out, time_out=True)
    if evaluation or matched_tracking:
        cfg.events.clear()
    elif push_curriculum:
        cfg.events.pop("push_robot", None)
    elif "push_robot" in cfg.events:
        cfg.events["push_robot"].func = _push_tracking_only
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.auto_reset = not evaluation
    cfg.episode_length_s = tracking_episode_steps / FPS if matched_tracking else 20.0
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4
    return StableMimicEnv(cfg, device=device)
