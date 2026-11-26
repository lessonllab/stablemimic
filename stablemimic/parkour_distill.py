"""Adapt the PHP Parkour on-policy DAgger/PPO objective to StableMimic's tracker.

Collection and GAE use the local real mjlab plant and RSL-RL storage. Loss,
phase statistics and annealing follow the PHP student PPO source. The existing
StableMimic gate, recovery expert, action std and actor normalizer stay fixed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import chain
from math import isfinite, log

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_conjugate, quat_mul, yaw_quat

from stablemimic.imagined_actor import freeze_for_tracking
from stablemimic.policy import StablePPO
from stablemimic.task import ACTION_CLIP, POLICY_JOINTS, _up, reference


END_EFFECTORS = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
JOINTS = len(POLICY_JOINTS)
TEACHER_ACTION = "php_teacher_action"
TEACHER_VALID = "php_teacher_valid"
PHASE_WEIGHT = "php_phase_weight"
MIN_ACTION_STD = 1e-6
TERMINATION_RAMP_EPOCHS = 10000


@dataclass(frozen=True)
class ParkourDistillConfig:
    ppo_start_epoch: int = 0
    dagger_end_epoch: int = 10000
    pure_distillation: bool = False
    bad_ref_pos_threshold: float = 0.5
    bad_ref_ori_threshold: float = 0.8
    bad_motion_body_pos_threshold: float = 0.5
    dagger_loss_coef: float = 10.0
    ppo_gate_warmup_samples: int = 500000
    ppo_gate_ema_alpha: float = 0.001
    ppo_gate_low: float = 0.5
    ppo_gate_pre_s: float = 1.0
    ppo_gate_quantile_lo: float = 0.50
    ppo_gate_quantile_hi: float = 0.95
    ppo_gate_adaptive: float = 1.0
    parkour_rollout: bool = False

    def __post_init__(self):
        if not 0 <= self.ppo_start_epoch < self.dagger_end_epoch:
            raise ValueError("Expected ppo_start_epoch before dagger_end_epoch")
        if any(not isfinite(value) or value < 0 for value in (
            self.bad_ref_pos_threshold, self.bad_ref_ori_threshold, self.bad_motion_body_pos_threshold,
            self.dagger_loss_coef, self.ppo_gate_pre_s, self.ppo_gate_warmup_samples,
        )):
            raise ValueError("Expected nonnegative finite teacher thresholds and phase settings")
        if not (0 < self.ppo_gate_ema_alpha <= 1 and 0 <= self.ppo_gate_low <= 1
                and 0 <= self.ppo_gate_quantile_lo < self.ppo_gate_quantile_hi <= 1
                and 0 <= self.ppo_gate_adaptive <= 1):
            raise ValueError("Invalid phase-EMA or quantile settings")

    def ppo_coefficient(self, iteration: int) -> float:
        if iteration < 0:
            raise ValueError("Use a zero-based training iteration")
        if self.pure_distillation:
            return 0.0
        return min(max((iteration - self.ppo_start_epoch) / (self.dagger_end_epoch - self.ppo_start_epoch), 0.0), 0.9)

    @staticmethod
    def termination_position_threshold(iteration: int) -> float:
        return 0.5 + 0.5 * min(max(iteration, 0) / TERMINATION_RAMP_EPOCHS, 1.0)


class PhaseResidualGate:
    """PHP residual EMA over global motion frames, independent of the policy's gate."""

    def __init__(self, frames: int, dt: float, options: ParkourDistillConfig, device):
        self.options = options
        self.pre_bins = round(options.ppo_gate_pre_s)
        bins = frames // max(round(1.0 / dt), 1) + 1
        self.frame_to_bin = (torch.arange(frames, device=device) * bins) // max(frames, 1)
        self.residual_sum = torch.zeros(bins, device=device)
        self.count = torch.zeros_like(self.residual_sum)
        self.seen = 0

    @torch.no_grad()
    def observe(self, frames: torch.Tensor, residual: torch.Tensor, valid: torch.Tensor) -> None:
        bins = self.frame_to_bin[frames]
        values = torch.where(valid, residual, 0.0)
        weight = valid.to(self.count)
        alpha = self.options.ppo_gate_ema_alpha
        step_sum = torch.zeros_like(self.residual_sum).index_add_(0, bins, values)
        step_count = torch.zeros_like(self.count).index_add_(0, bins, weight)
        self.residual_sum.mul_(1 - alpha).add_(step_sum, alpha=alpha)
        self.count.mul_(1 - alpha).add_(step_count, alpha=alpha)
        self.seen += int(valid.sum())

    def _table(self) -> torch.Tensor | None:
        options = self.options
        if self.seen < options.ppo_gate_warmup_samples or options.ppo_gate_adaptive == 0:
            return None
        seen = self.count > 1e-8
        if int(seen.sum()) < 8:
            return None
        values = self.residual_sum / self.count.clamp_min(1e-8)
        selected = values[seen]
        low = torch.quantile(selected, options.ppo_gate_quantile_lo)
        high = torch.quantile(selected, options.ppo_gate_quantile_hi)
        fraction = ((values - low) / (high - low).clamp_min(1e-8)).clamp(0, 1)
        fraction = torch.where(seen, fraction, 1.0)
        if self.pre_bins:
            window = torch.nn.functional.pad(fraction.view(1, 1, -1), (0, self.pre_bins), mode="replicate")
            fraction = torch.nn.functional.max_pool1d(window, self.pre_bins + 1, stride=1).view(-1)
        table = options.ppo_gate_low + (1 - options.ppo_gate_low) * fraction
        return 1 - options.ppo_gate_adaptive + options.ppo_gate_adaptive * table

    def weights(self, frames: torch.Tensor) -> torch.Tensor:
        table = self._table()
        if table is None:
            return torch.ones_like(frames, dtype=self.count.dtype)
        return table[self.frame_to_bin[frames]]

    def state_dict(self) -> dict:
        return {"frame_count": len(self.frame_to_bin), "seen": self.seen,
                "residual_sum": self.residual_sum.detach().cpu().clone(),
                "count": self.count.detach().cpu().clone()}

    def load_state_dict(self, state: dict) -> None:
        if state["frame_count"] != len(self.frame_to_bin):
            raise ValueError("Saved phase statistics use a different motion frame count")
        self.residual_sum.copy_(state["residual_sum"])
        self.count.copy_(state["count"])
        self.seen = int(state["seen"])


def tracking_label_errors(position, quat, goal_pos, goal_quat, extremities, goal_extremities):
    """PHP anchor position, projected-gravity difference and worst extremity error."""
    root_error = (position - goal_pos).norm(dim=-1)
    pose_error = (_up(quat) - _up(goal_quat)).abs()
    anchor = torch.cat((position[..., :2], goal_pos[..., 2:3]), dim=-1)
    rotation = yaw_quat(quat_mul(quat, quat_conjugate(goal_quat)))
    aligned = anchor[:, None] + quat_apply(
        rotation[:, None].expand(-1, extremities.shape[1], -1), goal_extremities - goal_pos[:, None],
    )
    end_error = (extremities - aligned).norm(dim=-1).amax(dim=-1)
    return root_error, pose_error, end_error


def combined_actor_loss(surrogate, entropy, student_mean, teacher_action, valid, phase_weight, *,
                        ppo_coef: float, entropy_coef: float, dagger_loss_coef: float):
    """PHP batch-mean loss and its two components. Each input row is a transition."""
    safe_teacher = torch.where(valid[:, None], teacher_action, student_mean.detach())
    residual = (student_mean - safe_teacher).square().mean(dim=-1)
    coefficient = phase_weight * ppo_coef
    policy_loss = (coefficient * (surrogate - entropy_coef * entropy)).mean()
    behavior_loss = ((1 - coefficient) * residual).mean()
    return policy_loss + dagger_loss_coef * behavior_loss, policy_loss, behavior_loss


class ParkourDistillPPO(StablePPO):
    """Train only the local nominal expert and critic on student-driven real rollouts."""

    def attach_teacher(self, wrapper, teacher, *, options: ParkourDistillConfig | None = None) -> ParkourDistillPPO:
        if hasattr(self, "phase_gate") or self.storage.step:
            raise ValueError("Attach the teacher once before collecting transitions")
        env = wrapper.unwrapped
        task = reference(env)
        if not task.cfg.matched_tracking or not env.cfg.auto_reset or env.cfg.events:
            raise ValueError("Use the nominal matched tracking environment")
        if self.rnd is not None or self.symmetry is not None or self.is_multi_gpu:
            raise ValueError("PHP tracking uses local single-device PPO with the simulator reward")
        self.wrapper, self.teacher, self.task = wrapper, teacher, task
        self.php_config = options if options is not None else ParkourDistillConfig()
        self.phase_gate = PhaseResidualGate(task.tracking.num_frames, env.step_dt, self.php_config, self.device)
        self.tracking_parameters = freeze_for_tracking(self._raw_actor)
        self._round = None
        self._end = torch.tensor([task.cfg.body_names.index(name) for name in END_EFFECTORS], device=self.device)
        self._real_end = task.body_rows[self._end]
        obs = self.storage.observations
        obs.set(TEACHER_ACTION, torch.zeros((*obs.batch_size, JOINTS), device=self.device))
        obs.set(TEACHER_VALID, torch.zeros(obs.batch_size, dtype=torch.bool, device=self.device))
        obs.set(PHASE_WEIGHT, torch.ones(obs.batch_size, device=self.device))
        if self.php_config.parkour_rollout:
            self._enable_php_rollout()
        return self

    def _enable_php_rollout(self) -> None:
        env = self.wrapper.unwrapped
        ordinary = env.termination_manager.get_term_cfg("stable_mimic")
        score_step = ordinary.func

        def termination_at_final_state(sim_env, **params):
            # The native manager's first termination pass precedes its usual
            # post-integration forward. PHP tests the actual successor state.
            sim_env.sim.forward()
            score_step(sim_env, **params)
            root, pose, extremities = self._tracking_errors(self.task.track_frame)
            data = self.task.robot.data
            finite = torch.cat((data.root_link_pos_w, data.root_link_quat_w, data.root_link_lin_vel_w,
                                data.root_link_ang_vel_w, data.joint_pos, data.joint_vel), dim=-1).isfinite().all(-1)
            threshold = self.php_config.termination_position_threshold(self._round)
            return ((root > threshold) | (pose > 0.8) | (extremities > threshold) | ~finite
                    | (self.task.track_frame >= self.task.track_end))

        ordinary.func = termination_at_final_state
        env.cfg.auto_reset = False
        distribution = self._raw_actor.distribution
        is_log = distribution.std_type == "log"
        self._std_param = distribution.log_std_param if is_log else distribution.std_param
        self._min_std_parameter = log(MIN_ACTION_STD) if is_log else MIN_ACTION_STD
        self._std_param.requires_grad_(True)
        for group in self.optimizer.param_groups:
            group["params"] = [p for p in group["params"] if p is not self._std_param]
        self.optimizer.add_param_group({"params": [self._std_param], "lr": 0.0})
        self._project_action_std()

    @torch.no_grad()
    def _project_action_std(self) -> None:
        if not self._std_param.isfinite().all():
            raise FloatingPointError("Nonfinite PHP action standard deviation")
        self._std_param.clamp_(min=self._min_std_parameter)

    def _set_std_lr(self) -> None:
        if self.php_config.parkour_rollout:
            self.optimizer.param_groups[-1]["lr"] = self.learning_rate if self.ppo_coef > 0.1 else 0.0

    def begin_round(self, iteration: int) -> None:
        if self.storage.step or self._round is not None:
            raise RuntimeError("Finish the previous rollout and update before starting a round")
        self.ppo_coef = self.php_config.ppo_coefficient(iteration)
        self._round = iteration
        self._returns_ready = False
        self._real_reward_sum = torch.zeros((), device=self.device)
        if self.php_config.parkour_rollout:
            self._project_action_std()
            self._set_std_lr()
            self._terminated_count = 0
            self._truncated_count = 0

    def _tracking_errors(self, frames):
        data = self.task.robot.data
        target = self.task.tracking.body[0][frames].clone()
        target[:, :, :2] += self.task.xy[:, None]
        target[:, :, 2] += self.wrapper.unwrapped.scene.env_origins[:, None, 2]
        if self.php_config.parkour_rollout:
            anchor = self.task.torso
            real_anchor = self.task.body_rows[anchor]
            pos = data.body_link_pos_w[:, real_anchor]
            quat = data.body_link_quat_w[:, real_anchor]
        else:
            anchor = 0
            pos, quat = data.root_link_pos_w, data.root_link_quat_w
        expected = self.task.tracking.body[1][frames, anchor]
        return tracking_label_errors(
            pos, quat, target[:, anchor], expected,
            data.body_link_pos_w[:, self._real_end], target[:, self._end],
        )

    def _label(self, frames):
        root, pose, end = self._tracking_errors(frames)
        teacher = self.teacher.act(self.wrapper.unwrapped)
        if teacher.shape != (len(frames), JOINTS):
            raise ValueError("Expected one raw StableMimic teacher action per real world")
        teacher = teacher.to(root)
        config = self.php_config
        valid = (teacher.isfinite().all(-1) & (root <= config.bad_ref_pos_threshold)
                 & (pose <= config.bad_ref_ori_threshold) & (end <= config.bad_motion_body_pos_threshold))
        return torch.where(valid[:, None], teacher.clamp(-ACTION_CLIP, ACTION_CLIP), 0.0), valid

    def _step_verified(self, sampled: torch.Tensor):
        if not (sampled.isfinite().all() & (sampled.abs() <= ACTION_CLIP).all()):
            raise FloatingPointError("A sampled student action would be altered by the physical clamp")
        manager = self.wrapper.unwrapped.action_manager
        process_action = manager.process_action
        previous_override = manager.__dict__.get("process_action")
        sent = []

        def inspect(native):
            sent.append(native.clone())
            return process_action(native)

        manager.process_action = inspect
        try:
            result = self.wrapper.step(sampled)
        finally:
            if previous_override is None:
                del manager.process_action
            else:
                manager.process_action = previous_override
        if len(sent) != 1:
            raise RuntimeError("Expected one real action-manager call per student step")
        applied = sent[0][:, self.task.to_policy]
        if not torch.equal(applied, sampled):
            raise RuntimeError("Executed action differs from the PPO student's sampled action")
        mean, std = self.transition.distribution_params
        recomputed = torch.distributions.Normal(mean, std).log_prob(applied).sum(-1)
        torch.testing.assert_close(recomputed, self.transition.actions_log_prob.reshape(-1), rtol=1e-6, atol=1e-6)
        return result

    def _record_and_reset_php(self, final_obs, rewards, dones, extras):
        env = self.wrapper.unwrapped
        terminated = env.reset_terminated.clone()
        truncated = env.reset_time_outs & ~terminated
        bonus = torch.zeros_like(rewards)
        if truncated.any():
            final_values = self.critic(final_obs).reshape(-1)
            bonus[truncated] = self.gamma * final_values[truncated]
        info = dict(extras)
        self.process_env_step(final_obs, rewards + bonus, dones,
                              {key: value for key, value in info.items() if key != "time_outs"})
        reset = dones.nonzero(as_tuple=False).flatten()
        if len(reset):
            env.reset(env_ids=reset)
            final_obs = self.wrapper.get_observations()
        self._terminated_count += int(terminated.sum())
        self._truncated_count += int(truncated.sum())
        info.update(time_outs=truncated, php_terminated=terminated, php_timeout_bootstrap=bonus)
        return final_obs, info

    @torch.no_grad()
    def collect_step(self, observations):
        if self._round is None or self.storage.step >= self.storage.num_transitions_per_env:
            raise RuntimeError("Begin a round with room for a physical transition")
        obs = observations.clone()
        frames = self.task.track_frame.clone()
        episode_step = self.wrapper.unwrapped.episode_length_buf.clone()
        teacher, valid = self._label(frames)
        if (not torch.equal(frames, self.task.track_frame)
                or not torch.equal(episode_step, self.wrapper.unwrapped.episode_length_buf)):
            raise RuntimeError("The teacher must query the pre-step state without advancing the simulator")
        phase = self.phase_gate.weights(frames)
        action = self.act(obs)
        mean = self.transition.distribution_params[0]
        residual = (mean - teacher).square().mean(dim=-1)
        obs.set(TEACHER_ACTION, teacher)
        obs.set(TEACHER_VALID, valid)
        obs.set(PHASE_WEIGHT, phase)
        next_obs, rewards, dones, extras = self._step_verified(action)
        if not rewards.isfinite().all():
            raise FloatingPointError("Nonfinite physical tracking reward")
        self._real_reward_sum += rewards.sum()
        if self.php_config.parkour_rollout:
            next_obs, extras = self._record_and_reset_php(next_obs, rewards, dones, extras)
        else:
            self.process_env_step(next_obs, rewards, dones, extras)
        self.phase_gate.observe(frames, residual, valid)
        return next_obs, rewards, dones, extras

    def compute_returns(self, obs) -> None:
        if self._round is None or self.storage.step != self.storage.num_transitions_per_env:
            raise RuntimeError("Compute GAE from a complete real rollout")
        super().compute_returns(obs)
        self._returns_ready = True

    def update(self) -> dict[str, float]:
        storage = self.storage
        if self._round is None or not self._returns_ready:
            raise RuntimeError("Collect one full real rollout and compute returns before updating")
        if not all(value.isfinite().all() for value in (storage.returns, storage.advantages)):
            raise FloatingPointError("Nonfinite GAE returns or advantages")
        observations = storage.observations
        stats = torch.zeros(6, device=self.device)
        for batch in storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            with torch.amp.autocast(device_type=torch.device(self.device).type,
                                    enabled=self.use_mixed_precision, dtype=torch.bfloat16):
                obs = batch.observations
                actor = self.actor
                mean, _ = actor.routing(obs)
                actor.distribution.update(mean)
                log_prob = actor.get_output_log_prob(batch.actions)
                entropy = actor.output_entropy
                ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
                advantage = batch.advantages.squeeze(-1)
                surrogate = -torch.minimum(ratio * advantage, ratio.clamp(1-self.clip_param, 1+self.clip_param) * advantage)
                values = self.critic(obs).float()
                sq = (values - batch.returns).square()
                if self.use_clipped_value_loss:
                    clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    sq = torch.maximum(sq, (clipped - batch.returns).square())
                value_loss = sq.mean()
                loss_actor, policy_loss, behavior = combined_actor_loss(
                    surrogate, entropy, mean, obs[TEACHER_ACTION], obs[TEACHER_VALID], obs[PHASE_WEIGHT],
                    ppo_coef=self.ppo_coef, entropy_coef=self.entropy_coef, dagger_loss_coef=self.php_config.dagger_loss_coef,
                )
                total = loss_actor + self.value_loss_coef * value_loss
            with torch.no_grad():
                kl = self._update_php_lr(actor, batch.old_distribution_params, obs[PHASE_WEIGHT])
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite PHP distillation/PPO objective")
                stats += torch.stack((policy_loss, value_loss, behavior, entropy.mean(), total, kl)).detach()
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            std = (self._std_param,) if self.php_config.parkour_rollout else ()
            parameters = chain(self.tracking_parameters, std, self.critic.parameters())
            torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            if self.php_config.parkour_rollout:
                self._project_action_std()

        steps = storage.num_envs * storage.num_transitions_per_env
        valid, weights = observations[TEACHER_VALID], observations[PHASE_WEIGHT]
        metrics = dict(zip(("policy_loss", "value_loss", "behavior", "entropy", "total_loss", "mean_kl"),
                           (stats / (self.num_mini_batches * self.num_learning_epochs)).tolist(), strict=True))
        metrics.update(ppo_coef=self.ppo_coef, effective_ppo_coef=float(weights.mean()) * self.ppo_coef,
                       teacher_valid_fraction=float(valid.float().mean()), phase_weight_mean=float(weights.mean()),
                       phase_weight_std=float(weights.std(unbiased=False)), phase_valid_seen=self.phase_gate.seen,
                       phase_bins_seen=int((self.phase_gate.count > 1e-8).sum()), physical_steps=steps,
                       executed_actions_verified=steps, old_log_probs_verified=steps,
                       reward=float(self._real_reward_sum) / steps, done_fraction=float(storage.dones.float().mean()),
                       learning_rate=self.learning_rate)
        if self.php_config.parkour_rollout:
            metrics.update(terminated=self._terminated_count, truncated=self._truncated_count,
                           php_termination_position_threshold=self.php_config.termination_position_threshold(self._round),
                           std_lr=self.optimizer.param_groups[-1]["lr"])
        self.critic.update_normalization(observations.flatten(0, 1))
        self._last_round = self._round
        self._round = None
        storage.clear()
        return metrics

    def _update_php_lr(self, actor, old, weight):
        if self.schedule != "adaptive" or self.ppo_coef <= 0.1 or self.desired_kl is None:
            return weight.new_zeros(())
        old_mean, old_std = old
        mean, std = actor.output_distribution_params
        kl_per_sample = (torch.log(std / old_std + 1e-5)
                         + (old_std.square() + (old_mean - mean).square()) / (2 * std.square()) - 0.5).sum(-1)
        kl = (kl_per_sample * weight).sum() / weight.sum().clamp_min(1e-6)
        if kl > 2 * self.desired_kl:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif 0 < kl < 0.5 * self.desired_kl:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
        self._set_std_lr()
        return kl

    def save(self) -> dict:
        state = super().save()
        if hasattr(self, "phase_gate"):
            if self._round is not None:
                raise RuntimeError("Save PHP training checkpoints between completed rounds")
            state["parkour_distill_state"] = {"config": asdict(self.php_config), "phase_gate": self.phase_gate.state_dict(),
                                             "last_round": getattr(self, "_last_round", None)}
        return state

    def load(self, loaded_dict, load_cfg=None, strict=True):
        resume = load_cfg is None or load_cfg.get("parkour_distill", False)
        state = loaded_dict.get("parkour_distill_state") if resume else None
        if state is not None and (not hasattr(self, "phase_gate")
                                  or ParkourDistillConfig(**state["config"]) != self.php_config):
            raise ValueError("Attach the same PHP configuration before loading this training state")
        result = super().load(loaded_dict, load_cfg, strict)
        if state is not None:
            self.phase_gate.load_state_dict(state["phase_gate"])
            self._last_round = state["last_round"]
            if self.php_config.parkour_rollout:
                self._project_action_std()
        return result

