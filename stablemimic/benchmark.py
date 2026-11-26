"""Deterministic mjlab evaluation of tracking and post-fall command resumption."""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from stablemimic.motions import FPS
from stablemimic.task import _body_relative, _up, falling, reference, standing


TRACKING_METRICS = ("mpbpe_mm", "mjae_rad", "mjave_rad_s", "rel_acc_mm_per_frame2")
POST_FALL_METRICS = (
    "limb_speed_p95_m_s", "max_joint_speed_p95_rad_s", "max_joint_target_rate_p95_rad_s",
    "max_joint_torque_p95_nm", "max_body_speed_p95_m_s", "limb_path_m", "positive_work_j",
    "pelvis_xy_displacement_m",
)
LIMB_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
STAND_TICKS = round(0.5 * FPS)
FOLLOW_TICKS = round(0.5 * FPS)
WARMUP_TICKS = round(0.5 * FPS)
WINDOW_TICKS = 3 * FPS
PUSH_START_TICK = FPS
PUSH_DURATION_TICKS = round(0.2 * FPS)


def _push_schedule(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one magnitude in each force stratum of each world direction."""
    axes = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], device="cpu")
    trials = torch.arange(count, device="cpu")
    groups = trials * len(axes) // count
    sizes = torch.bincount(groups, minlength=len(axes))
    starts = sizes.cumsum(0) - sizes
    rng = torch.Generator(device="cpu").manual_seed(seed)
    offset = trials - starts[groups] + torch.rand(count, generator=rng, device="cpu")
    return axes[groups], 525 + 50 * offset / sizes[groups]


def _sample_start_offsets(lengths: torch.Tensor, count: int, horizon: int, seed: int) -> torch.Tensor:
    """Spread trials over each dance, leaving enough frames for the entire push test."""
    lengths = lengths.cpu()
    available = lengths - horizon - 1
    if (available < 0).any():
        raise ValueError("Each sampled dance must cover the full evaluation horizon")
    trials = torch.arange(count)
    clips = trials % len(lengths)
    per_clip = torch.bincount(clips, minlength=len(lengths))
    generator = torch.Generator().manual_seed(seed + 17)
    repetition = torch.empty_like(trials)
    for clip, n in enumerate(per_clip.tolist()):
        repetition[clips == clip] = torch.randperm(n, generator=generator)
    fraction = (repetition + torch.rand(count, generator=generator)) / per_clip[clips]
    return (fraction * (available[clips] + 1)).long().minimum(available[clips])


def _means(sums: torch.Tensor, counts: torch.Tensor) -> list:
    return (sums / counts.clamp_min(1)).masked_fill(counts == 0, float("nan")).tolist()


def _metrics(names: tuple[str, ...], values: list[float]) -> dict:
    return {name: value if math.isfinite(value) else None for name, value in zip(names, values, strict=True)}


class _TrackingTrajectory:
    """Accumulate consecutive pelvis samples in a fixed ground-plane frame."""

    def __init__(self, actual: torch.Tensor, target: torch.Tensor, runtime_xy: torch.Tensor,
                 actual_quat: torch.Tensor, target_quat: torch.Tensor):
        self.initial_offset = actual[:, :2] - target[:, :2]
        self.previous_actual = actual[:, :2]
        self.previous_target = target[:, :2]
        self.sums = actual.new_zeros((len(actual), 5))
        self.counts = torch.zeros((len(actual), 4), dtype=torch.long, device=actual.device)
        heading_dot = (yaw_quat(actual_quat) * yaw_quat(target_quat)).sum(-1).abs()
        self.add(actual, target, runtime_xy, heading_dot, falling(actual, _up(actual_quat)),
                 falling(target, _up(target_quat)), torch.ones_like(heading_dot, dtype=torch.bool))

    def add(self, actual: torch.Tensor, target: torch.Tensor, runtime_xy: torch.Tensor,
            heading_dot: torch.Tensor, actual_low: torch.Tensor, target_low: torch.Tensor,
            valid: torch.Tensor) -> None:
        actual_xy, target_xy = actual[:, :2], target[:, :2]
        values = torch.stack((
            (actual_xy - self.previous_actual).norm(dim=-1),
            (target_xy - self.previous_target).norm(dim=-1),
            (actual_xy - target_xy - self.initial_offset).norm(dim=-1),
            (actual_xy - runtime_xy).norm(dim=-1),
            2 * torch.rad2deg(heading_dot.clamp(0, 1).acos()),
        ), dim=-1)
        self.sums += torch.where(valid[:, None], values, 0.0)
        self.counts += valid[:, None] & torch.stack((valid, target_low, actual_low, target_low & actual_low), dim=-1)
        self.previous_actual, self.previous_target = actual_xy, target_xy


def _trajectory_metrics(sums: list[float], counts: list[int]) -> dict:
    actual_path, reference_path, initial_error, runtime_error, heading_error = sums
    frames, target_low, actual_low, matched = counts
    return {
        "frames": frames,
        "actual_pelvis_xy_path_m": actual_path,
        "reference_pelvis_xy_path_m": reference_path,
        "mean_pelvis_xy_error_initial_align_m": initial_error / frames,
        "mean_pelvis_xy_error_runtime_align_m": runtime_error / frames,
        "mean_pelvis_heading_error_deg": heading_error / frames,
        "target_low_pose_frames": target_low,
        "actual_low_pose_frames": actual_low,
        "matched_low_pose_frames": matched,
        "missed_target_low_pose_frames": target_low - matched,
        "unexpected_actual_low_pose_frames": actual_low - matched,
    }


def _capture_pose(task, selected: slice, origins: torch.Tensor, out: torch.Tensor, frame_out: torch.Tensor) -> None:
    data = task.robot.data
    frame = task.track_frame[selected]
    target = task.tracking.states[frame]
    out[:, 0, :3] = data.root_link_pos_w[selected] - origins[selected]
    out[:, 0, 3:7] = data.root_link_quat_w[selected]
    out[:, 0, 7:] = data.joint_pos[selected]
    out[:, 1, :7] = target[:, :7]
    out[:, 1, :2] += task.xy[selected] - origins[selected, :2]
    out[:, 1, 7:] = target[:, 13:42]
    frame_out.copy_(frame)


@torch.inference_mode()
def evaluate(env, actor, case: str, *, steps: int | None, seed: int, record_trial: int | None = None,
             sample_dance_phase: bool = False, record_first_failure: bool = False,
             record_worst_tracking: bool = False, sample_tracking_phase: bool = False) -> dict:
    if case not in ("tracking", "push", "static"):
        raise ValueError(f"Unknown evaluation case {case!r}")
    dt = env.step_dt
    if not math.isclose(dt, 1 / FPS, abs_tol=1e-6):
        raise ValueError(f"Evaluation requires {FPS} Hz control for the prepared references")

    task = reference(env)
    count, device = env.num_envs, env.device
    if sample_dance_phase or sample_tracking_phase:
        if (sample_dance_phase and case != "push") or (sample_tracking_phase and (case != "tracking" or not steps)):
            raise ValueError("Use fixed-duration tracking windows or push trials when sampling the initial phase")
        lengths = task.tracking.ends - task.tracking.starts
        task.eval_start_offsets = _sample_start_offsets(lengths, count, steps or 20 * FPS, seed).to(device)
    else:
        task.eval_start_offsets = None
    obs, _ = env.reset()
    data = task.robot.data
    origins = env.scene.env_origins
    initial_frame = task.track_frame.clone()
    last_frame = task.track_end.clone()
    command_steps = last_frame - initial_frame
    if steps is None:
        steps = int(command_steps.max()) if case == "tracking" else 20 * FPS
    if steps < 1:
        raise ValueError("Evaluation must execute at least one control step")
    if record_worst_tracking and case != "tracking":
        raise ValueError("Recording the highest tracking error requires a tracking evaluation")
    if sum((record_trial is not None, record_first_failure, record_worst_tracking)) > 1:
        raise ValueError("Choose one recording criterion")
    automatic_selection = record_first_failure or record_worst_tracking
    recording = record_trial is not None or automatic_selection
    if recording:
        if record_trial is not None and not 0 <= record_trial < count:
            raise ValueError(f"Record trial must be between 0 and {count - 1}")
        selected = slice(None) if automatic_selection else slice(record_trial, record_trial + 1)
        n = count if automatic_selection else 1
        record_steps = list(range(0, steps + 1, 2))
        if record_steps[-1] != steps:
            record_steps.append(steps)
        trial_poses = data.joint_pos.new_empty((len(record_steps), n, 2, 7 + data.joint_pos.shape[-1]))
        trial_frames = initial_frame.new_empty((len(record_steps), n))
        _capture_pose(task, selected, origins, trial_poses[0], trial_frames[0])
        trial_actions = data.joint_pos.new_empty((steps, n, data.joint_pos.shape[-1]))
        trial_weights = None

    position = data.root_link_pos_w - origins
    initial_orientation = data.root_link_quat_w.clone()
    trajectory = None
    if case == "tracking":
        initial_target = task.tracking.body[0][initial_frame, 0]
        initial_runtime_xy = initial_target[:, :2] + task.xy - origins[:, :2]
        trajectory = _TrackingTrajectory(position, initial_target, initial_runtime_xy, initial_orientation,
                                         task.tracking.body[1][initial_frame, 0])
    not_seen = torch.full((count,), -1, dtype=torch.long, device=device)
    first_fall = torch.where(falling(position, _up(initial_orientation)), 0, not_seen)
    stood, resumed, aligned = (not_seen.clone() for _ in range(3))
    alignment_events = task.alignment_events.clone()
    stable_time, tracking_time = (torch.zeros_like(not_seen) for _ in range(2))
    fall_xy = position[:, :2].clone()
    resume_xy = torch.zeros_like(fall_xy)
    refell = torch.zeros(count, dtype=torch.bool, device=device)
    clock_valid = torch.ones_like(refell)
    peak_height = position[:, 2].clone()

    metric_sum = torch.zeros((count, len(TRACKING_METRICS)), device=device)
    prev_error = prev_prev_error = torch.zeros((count, len(task.body_rows), 3), device=device)
    history = None
    if case != "tracking":
        limb_rows = [task.cfg.body_names.index(name) for name in LIMB_NAMES]
        history = torch.full((steps, count, len(POST_FALL_METRICS) - 1), float("nan"), device=device)
        previous_target = data.joint_pos.clone()  # mjlab holds the reset joint pose before the first action.
    if case == "push":
        directions, forces = _push_schedule(count, seed)
        wrench = (directions * forces[:, None]).to(device=device, dtype=data.joint_pos.dtype)[:, None]
        zeros = torch.zeros_like(wrench)
        torso_body = task.body_rows[task.torso].reshape(1)

    push_active = False
    try:
        for step in range(1, steps + 1):
            if case == "push" and step == PUSH_START_TICK + 1:
                task.robot.write_external_wrench_to_sim(wrench, zeros, body_ids=torso_body)
                push_active = True
            if push_active and step == PUSH_START_TICK + PUSH_DURATION_TICKS + 1:
                task.robot.write_external_wrench_to_sim(zeros, zeros, body_ids=torso_body)
                push_active = False

            action, weights = actor.routing(obs)
            if not torch.isfinite(action).all().item():
                raise FloatingPointError(f"Nonfinite action at control step {step}")
            if recording:
                trial_actions[step - 1].copy_(action[selected])
                if weights is not None:
                    if trial_weights is None:
                        trial_weights = weights.new_empty((steps, n, weights.shape[-1]))
                    trial_weights[step - 1].copy_(weights[selected])
            obs, _, terminated, truncated, _ = env.step(action)
            if (terminated | truncated).any().item():
                raise RuntimeError("Benchmark environment terminated before the rollout ended")

            position = data.root_link_pos_w - origins
            orientation = data.root_link_quat_w
            up = _up(orientation)
            frame = task.track_frame
            advancing = step <= command_steps
            live = advancing | (case != "tracking")
            clock_valid &= frame == torch.minimum(initial_frame + step, last_frame)
            if recording and (step % 2 == 0 or step == steps):
                index = (step + 1) // 2
                _capture_pose(task, selected, origins, trial_poses[index], trial_frames[index])
            fallen_now = falling(position, up) & live
            new_fall = (first_fall < 0) & fallen_now
            first_fall = torch.where(new_fall, step, first_fall)
            fall_xy = torch.where(new_fall[:, None], position[:, :2], fall_xy)
            upright_now = standing(position, up, data.root_link_lin_vel_w) & live
            after_fall = (first_fall >= 0) & (step > first_fall)
            stable_time = torch.where(after_fall & upright_now, stable_time + 1, 0)
            stable = stable_time >= STAND_TICKS
            stood = torch.where((stood < 0) & stable, step, stood)
            alignment_events = torch.where(live, task.alignment_events, alignment_events)
            aligned = torch.where((aligned < 0) & (alignment_events > 0), step, aligned)

            track_pos = task.tracking.body[0][frame]
            target_orientation = task.tracking.body[1][frame, 0]
            track_yaw = yaw_quat(target_orientation)
            actual_yaw = yaw_quat(orientation)
            body_pos = data.body_link_pos_w[:, task.body_rows]
            actual = _body_relative(body_pos - body_pos[:, :1], actual_yaw)
            target = _body_relative(track_pos - track_pos[:, :1], track_yaw)
            error = actual - target
            body_error = torch.linalg.vector_norm(error, dim=-1).mean(-1)
            q = task.tracking.states[frame, 13:42]
            dq = task.tracking.states[frame, 42:]
            velocity = data.joint_vel
            joint_error = (data.joint_pos - q).abs().mean(-1)
            velocity_error = (velocity - dq).abs().mean(-1)
            acc_error = torch.linalg.vector_norm(error - 2 * prev_error + prev_prev_error, dim=-1).mean(-1)
            prev_prev_error, prev_error = prev_error, error
            tracked = (step > WARMUP_TICKS) & advancing
            acc_tracked = (step > WARMUP_TICKS + 2) & advancing
            errors = torch.stack((body_error * 1000, joint_error, velocity_error), dim=1)
            metric_sum[:, :3] += torch.where(tracked[:, None], errors, 0)
            metric_sum[:, 3] += torch.where(acc_tracked, acc_error * 1000, 0)
            peak_height = torch.where(live, torch.maximum(peak_height, position[:, 2]), peak_height)

            heading_dot = (actual_yaw * track_yaw).sum(-1).abs()
            heading_ok = heading_dot >= math.cos(math.radians(45) / 2)
            target_xy = track_pos[:, 0, :2] + task.xy
            if trajectory is not None:
                target_low = falling(track_pos[:, 0], _up(target_orientation))
                trajectory.add(position, track_pos[:, 0], target_xy - origins[:, :2], heading_dot,
                               fallen_now, target_low, advancing)
            xy_ok = torch.linalg.vector_norm(data.root_link_pos_w[:, :2] - target_xy, dim=-1) < 0.35
            follows = (stable & (step > stood) & (aligned > first_fall) & advancing & heading_ok & xy_ok
                       & (body_error < 0.14) & (joint_error < 0.35))
            tracking_time = torch.where(follows, tracking_time + 1, 0)
            new_resume = (resumed < 0) & (tracking_time >= FOLLOW_TICKS)
            resumed = torch.where(new_resume, step, resumed)
            resume_xy = torch.where(new_resume[:, None], position[:, :2], resume_xy)
            refell |= (resumed >= 0) & fallen_now

            if history is not None:
                # A fall at reset uses the first WINDOW_TICKS samples that have executed control.
                in_window = (first_fall >= 0) & (step < first_fall.clamp_min(1) + WINDOW_TICKS)
                body_speed = torch.linalg.vector_norm(data.body_link_lin_vel_w[:, task.body_rows], dim=-1)
                limb_speed = body_speed[:, limb_rows]
                target_pos = data.joint_pos_target
                torque = data.qfrc_actuator
                samples = torch.stack((
                    limb_speed.amax(-1), velocity.abs().amax(-1),
                    (target_pos - previous_target).abs().amax(-1) / dt, torque.abs().amax(-1),
                    body_speed.amax(-1), limb_speed.sum(-1), (torque * velocity).clamp_min(0).sum(-1),
                ), dim=1)
                history[step - 1] = torch.where(in_window[:, None], samples, float("nan"))
                previous_target.copy_(target_pos)
    finally:
        if push_active:
            task.robot.write_external_wrench_to_sim(zeros, zeros, body_ids=torso_body)

    if not clock_valid.all().item():
        raise RuntimeError("Benchmark command did not advance frame-by-frame to the end of its clip")
    if not torch.isfinite(metric_sum).all().item():
        raise FloatingPointError("Nonfinite tracking metrics")

    command_complete = command_steps <= steps
    scored = (command_steps.clamp_max(steps) - WARMUP_TICKS).clamp_min(0)
    acc_scored = (scored - 2).clamp_min(0)
    metric_count = torch.stack((scored, scored, scored, acc_scored), dim=1)
    had_fall = first_fall >= 0
    reacquired = (resumed >= 0) & (alignment_events == 1)
    fell_after_push = first_fall > PUSH_START_TICK
    passed = reacquired & fell_after_push if case == "push" else reacquired
    first_stood = int((stood >= 0).sum())
    first_resumed = int((resumed >= 0).sum())
    completed_without_fall = command_complete & ~had_fall

    tracking_errors = _means(metric_sum, metric_count)
    trajectory_rows = None
    if trajectory is not None:
        if not torch.isfinite(trajectory.sums).all().item():
            raise FloatingPointError("Nonfinite tracking trajectory diagnostics")
        trajectory_rows = [_trajectory_metrics(sums, counts) for sums, counts in
                           zip(trajectory.sums.tolist(), trajectory.counts.tolist(), strict=True)]
    clip_ids = task.tracking.clip_id[initial_frame].tolist()
    trials = []
    for i, values in enumerate(zip(
        initial_frame.tolist(), task.track_frame.tolist(), first_fall.tolist(), stood.tolist(),
        aligned.tolist(), resumed.tolist(), alignment_events.tolist(), passed.tolist(), strict=True,
    )):
        start, end, fall, stand, alignment, resume, events, success = values
        entry = {
            "trial": i, "clip": task.tracking.names[clip_ids[i]],
            "initial_command_frame": start, "final_command_frame": end, "clip_complete": bool(command_complete[i]),
            "tracking_frames_scored": int(scored[i]), "acceleration_frames_scored": int(acc_scored[i]),
            "tracking_errors": _metrics(TRACKING_METRICS, tracking_errors[i]),
            "fall_step": fall, "standing_step": stand, "alignment_step": alignment, "alignment_events": events,
            "resumption_step": resume, "resumption_command_frame": start + resume if resume >= 0 else None,
            "refell_after_resumption": bool(refell[i]), "success": success,
        }
        if case == "push":
            entry.update(force_newtons=float(forces[i]), direction=directions[i].tolist(),
                         force_vector_world_n=wrench[i, 0].tolist(), fell_after_push=bool(fell_after_push[i]))
        if case == "tracking":
            entry["completed_without_fall"] = bool(completed_without_fall[i])
        if trajectory_rows is not None:
            entry["tracking_trajectory"] = trajectory_rows[i]
        if case == "static":
            gravity = initial_orientation.new_tensor([0.0, 0.0, 1.0])
            projected = quat_apply_inverse(initial_orientation[i:i + 1], gravity[None])[0]
            axis = int(projected[:2].abs().argmax())
            entry["fallen_pose"] = (("prone" if projected[0] < 0 else "supine") if axis == 0
                                    else ("left_side" if projected[1] < 0 else "right_side"))
        trials.append(entry)

    success_definition = "Post-fall recovery requires resumption_step >= 0 and alignment_events == 1 for the evaluated trial"
    if case == "push":
        success_definition += " and fell_after_push"
    result = {
        "case": case, "steps": steps, "horizon_s": steps * dt, "seed": seed,
        "control_hz": FPS, "physics_dt_s": env.physics_dt,
        "trials": count, "clips": list(dict.fromkeys(entry["clip"] for entry in trials)),
        "completed_clips": int(command_complete.sum()), "tracking_init_excluded_s": WARMUP_TICKS * dt,
        "tracking_frames_scored": int(scored.sum()), "acceleration_frames_scored": int(acc_scored.sum()),
        "fell": int(had_fall.sum()), "stood": first_stood, "resumed": int(passed.sum()),
        "first_stood": first_stood, "first_resumed": first_resumed, "refell_after_resumption": int(refell.sum()),
        "reacquired_command": int(reacquired.sum()), "resets_during_rollout": 0,
        "outcome_definitions": {
            "first_stood": "Count of trials with standing_step >= 0",
            "first_resumed": "Count of trials with resumption_step >= 0",
            "refell_after_resumption": "Count of trials with a fall after the first resumption_step",
            "reacquired_command": "Count of trials with resumption_step >= 0 and alignment_events == 1",
            "resumed": "Count of trials with success",
            "success": success_definition,
        },
        "paper_fall_definition": "pelvis height < 0.50 m or tilt > 60 deg",
        "stand_definition": "height >= 0.64 m, tilt <= 28 deg, |vz| < 0.35 m/s for 0.5 s",
        "resumption_definition": (
            "after standing and an XY realignment, track consecutive advancing frames for 0.5 s "
            "with yaw-aligned mean body error < 0.14 m, joint MAE < 0.35 rad, pelvis XY error < 0.35 m "
            "and heading error <= 45 deg"
        ),
        "peak_pelvis_height_mean_m": float(peak_height.mean()), "episodes": trials,
        **_metrics(TRACKING_METRICS, _means(metric_sum.sum(0), metric_count.sum(0))),
    }
    if case == "push":
        result.update(
            fell_before_or_at_push=int((had_fall & ~fell_after_push).sum()),
            fell_after_push=int(fell_after_push.sum()),
            push={"body": "torso_link", "point": "body center of mass", "direction_frame": "world",
                  "start_s": PUSH_START_TICK * dt, "duration_s": PUSH_DURATION_TICKS * dt,
                  "applied_duration_s": min(max(steps - PUSH_START_TICK, 0), PUSH_DURATION_TICKS) * dt},
        )
        result["dance_start_protocol"] = ("stratified across each clip with a complete horizon"
                                          if sample_dance_phase else "first frame of each clip")
        if sample_dance_phase:
            for trial, offset in zip(trials, task.eval_start_offsets.tolist(), strict=True):
                trial["start_frame_in_clip"] = offset
    if case == "static":
        result["static_protocol"] = "fallen pose at rest with an advancing tracking command"
    if case == "tracking":
        if sample_tracking_phase:
            result["tracking_window"] = {"steps": steps, "seed": seed,
                                         "offsets": task.eval_start_offsets.tolist()}
            result["windows_without_fall"] = int((first_fall < 0).sum())
        result["completed_clips_without_fall"] = int(completed_without_fall.sum())
        result["outcome_definitions"]["completed_clips_without_fall"] = "Count of trials with clip_complete and fall_step < 0"
    if trajectory is not None:
        result["tracking_trajectory"] = _trajectory_metrics(trajectory.sums.sum(0).tolist(),
                                                            trajectory.counts.sum(0).tolist())
        result["outcome_definitions"]["tracking_trajectory"] = (
            "Samples include the initial frame and each advancing frame through each clip's last scored frame. "
            "Path lengths are summed in a fixed ground-plane frame. Initial alignment translates reference XY once at reset. "
            "Runtime alignment follows the live translation offset. Heading uses the shortest world-yaw angle. "
            "Means are weighted by the number of samples and frame counts are summed across clips."
        )
        result["outcome_definitions"]["matched_low_pose_frames"] = (
            "The actual and target pelvis both satisfy height < 0.50 m or tilt > 60 degrees on the same frame. "
            "This counts the low-pose category independently of pose accuracy."
        )
    if history is not None:
        result["success_rate"] = int(passed.sum()) / count
        result["outcome_definitions"]["success_rate"] = "Trials with success divided by all trials"
        _add_post_fall_metrics(result, history, first_fall, fall_xy, torch.where(passed[:, None], resume_xy, position[:, :2]), dt)
    if record_first_failure:
        criterion = "completed_without_fall" if case == "tracking" else "success"
        record_trial = next((entry["trial"] for entry in trials if not entry[criterion]), None)
    if record_worst_tracking:
        scored_trials = [entry for entry in trials if entry["tracking_errors"]["mpbpe_mm"] is not None]
        if scored_trials:
            record_trial = max(scored_trials, key=lambda entry: entry["tracking_errors"]["mpbpe_mm"])["trial"]
    if record_trial is not None:
        index = record_trial if automatic_selection else 0
        actual, target = trial_poses[:, index].cpu().numpy().transpose(1, 0, 2)
        result["_recording"] = {
            "trial": record_trial,
            "joint_names": list(task.robot.joint_names),
            "steps": record_steps, "command_frames": trial_frames[:, index].cpu().numpy(),
            "qpos": actual, "reference_qpos": target,
            "action_steps": list(range(steps)), "policy_actions": trial_actions[:, index].cpu().numpy(),
        }
        if trial_weights is not None:
            result["_recording"]["gate_weights"] = trial_weights[:, index].cpu().numpy()
    return result


def _add_post_fall_metrics(result, history, first_fall, fall_xy, end_xy, dt):
    percentiles = torch.nanquantile(history[..., :5], 0.95, dim=0)
    integrals = history[..., 5:].nansum(0) * dt
    displacement = torch.linalg.vector_norm(end_xy - fall_xy, dim=-1)
    values = torch.cat((percentiles, integrals, displacement[:, None]), dim=1)
    observed = first_fall >= 0
    samples = (len(history) - first_fall.clamp_min(1) + 1).clamp(0, WINDOW_TICKS) * observed
    full = samples == WINDOW_TICKS
    summary = _metrics(POST_FALL_METRICS, torch.cat((
        values[full, :-1].mean(0), values[observed, -1:].mean(0),
    )).tolist())
    result.update(
        post_fall_window_s=WINDOW_TICKS * dt, post_fall_full_windows=int(full.sum()),
        post_fall_partial_windows=int(((samples > 0) & ~full).sum()),
        post_fall_limb_bodies=list(LIMB_NAMES), post_fall_metrics=summary,
        post_fall_aggregation=(
            "Mean of complete windows. P95 uses the per-frame maximum across limbs or joints. "
            "Limb path and positive work integrate summed speeds and positive joint powers. "
            "Pelvis XY displacement uses every observed fall, ending at successful resumption or rollout end."
        ),
        max_body_speed_p95_mean_m_s=summary["max_body_speed_p95_m_s"],
        max_joint_torque_p95_mean_nm=summary["max_joint_torque_p95_nm"],
        positive_work_mean_j=summary["positive_work_j"],
    )
    for entry, sample_count, row in zip(result["episodes"], samples.tolist(), values.tolist(), strict=True):
        entry["post_fall_window_frames"] = sample_count
        entry["post_fall_metrics"] = _metrics(POST_FALL_METRICS, row) if sample_count else None
