"""Train and evaluate a local native recovery expert independently of the StableMimic baseline."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import signal
from statistics import mean
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from stablemimic.benchmark import evaluate
from stablemimic.cli import _actor, _export_graph, _json, _load_actor, _paths
from stablemimic.mbrl_recovery import (
    ACTOR_INPUTS,
    RECOVERY_CLIPS,
    RecoveryMixture,
    constrain_recovery_actor,
    install_recovery_training,
    load_recovery_deployment,
    make_recovery_env,
    prepare_recovery_bank,
    recovery_actor_snapshot,
)
from stablemimic.model_experiment import DEFAULT_OFFICIAL, official_source
from stablemimic.task import FPS, POLICY_JOINTS, falling, make_env, reference, standing

TASK = "SuperMimic-GenCoord-G1"
DATA = Path(__file__).resolve().parents[1] / "motion_data_npz/stablemimic_v1"


def _file_record(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def _save(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _optimizers(runner):
    learner = runner.policy_learner
    return {"actor": learner.actor_optimizers, "critic": learner.critic_optimizers,
            "world_model": runner.world_model_learner.optimizers}


def _save_training(args, runner, initialization, fingerprint, progress, ratio):
    actor = recovery_actor_snapshot(runner, initialization)
    tick = progress["iteration"]
    assert tick == actor["iteration"]
    replay = runner.replay_buffer
    device = torch.device(runner.device)
    state = {
        "fingerprint": fingerprint,
        "initialization": initialization,
        "progress": progress,
        "actor": actor["actor"],
        "critic": runner.policy_learner.critic.state_dict(),
        "world_model": runner._wm.bundle(),
        "optimizers": {name: [opt.state_dict() for opt in group] for name, group in _optimizers(runner).items()},
        "replay": {"fields": dict(replay._storage.items()), "size": replay.num_transitions, "cursor": replay._step},
        "replay_ratio_cursor": ratio._prev,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    _save(args.run / "training_latest.pt", state)
    _save(args.run / f"recovery_{tick}.pt", {**actor, **progress})
    print(json.dumps({"snapshot_tick": tick, "elapsed_s": progress["elapsed_s"]}), flush=True)


def _restore_training(runner, saved, ratio):
    learner = runner.policy_learner
    constrain_recovery_actor(learner.actor)
    learner.actor.load_state_dict(saved["actor"], strict=True)
    learner.critic.load_state_dict(saved["critic"], strict=True)
    runner._wm.load_bundle(saved["world_model"])
    for name, opts in _optimizers(runner).items():
        for opt, value in zip(opts, saved["optimizers"][name], strict=True):
            opt.load_state_dict(value)
    replay = runner.replay_buffer
    prior = saved["replay"]
    for name, values in prior["fields"].items():
        replay._storage[name].copy_(values)
    replay.num_transitions, replay._step = prior["size"], prior["cursor"]
    if replay.num_transitions:
        # A new simulator resets every episode. Mark the last saved sample so a
        # dynamics sequence cannot accidentally cross the restart.
        replay._storage["truncated"][:, (replay._step - 1) % replay.buffer_size] = True
    runner.env.unwrapped.common_step_counter = saved["progress"]["iteration"]
    ratio._prev = saved["replay_ratio_cursor"]
    torch.set_rng_state(saved["torch_rng"])
    device = torch.device(runner.device)
    if device.type == "cuda" and saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state(saved["cuda_rng"], device)


def _time_limit(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("Include a UTC offset in the local stop time")
    return parsed.timestamp()


def train(args):
    from stablemimic.mbrl_recovery import VELOCITY_FIELDS

    if (min(args.num_envs, args.iterations, args.snapshot_every, args.batch_size, args.width,
            args.log_every, args.replay_ratio, args.wm_batches, args.wm_horizon, args.policy_horizon) < 1
            or args.buffer_size < args.wm_horizon or args.warmup_ticks < 0):
        raise ValueError("Use positive training dimensions and a buffer large enough for a model rollout")
    if args.run.exists():
        raise FileExistsError(args.run)
    official = official_source(args.official_src)
    from supermimic.runners.supermimic_runner import Ratio, SuperMimicRunner, SuperMimicRunnerCfg
    from supermimic.scripts.train_utils import setup_device

    start = time.monotonic()
    args.run = args.run.resolve()
    sources = sorted((args.data / "recovery").glob("*.npz"))
    fingerprint = {"official": official, "motion_files": [_file_record(p) for p in sources],
                   "actor_inputs": ACTOR_INPUTS,
                   **{name: getattr(args, name) for name in
                      ("seed", "num_envs", "width", "batch_size", "buffer_size", "replay_ratio", "wm_batches",
                       "wm_horizon", "policy_horizon", "warmup_ticks", "static_fraction", "hold_steps")}}
    prior = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if prior is not None and (prior["fingerprint"] != fingerprint
                              or prior["progress"]["iteration"] >= args.iterations):
        raise ValueError("Resume with identical model, sampling and data settings and a later target tick")
    if args.stop_at is not None and time.time() >= args.stop_at:
        raise ValueError("The training deadline has passed")

    cfg = SuperMimicRunnerCfg(run_name=args.run.name, max_iterations=args.iterations, buffer_size=args.buffer_size,
                              log_interval=args.log_every, save_interval=args.snapshot_every, sampling_mode="uniform",
                              replay_ratio=args.replay_ratio, dynamics_hidden_dims=(args.width,) * 3)
    cfg.policy.batch_size, cfg.wm.batch_size = args.batch_size, args.batch_size
    cfg.policy.horizon, cfg.wm.horizon = args.policy_horizon, args.wm_horizon
    cfg.wm.num_batches = args.wm_batches
    # Preserve the upstream ratio of fitted replay transitions to physical transitions.
    ratio = Ratio(args.num_envs / cfg.wm.num_batches / cfg.wm.batch_size / cfg.wm.horizon * cfg.replay_ratio)
    stop = False

    def request_stop(_sig, _frame):
        nonlocal stop
        stop = True

    def stop_due():
        return stop or (args.stop_at is not None and time.time() >= args.stop_at)

    handlers = {}
    env = None
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            handlers[sig] = signal.signal(sig, request_stop)
        device = setup_device(args.device)
        bank = prepare_recovery_bank(sources, args.run / "motion_bank", hold_steps=args.hold_steps)
        env = make_recovery_env(bank, num_envs=args.num_envs, device=device, seed=args.seed,
                                static_fraction=args.static_fraction)
        runner = SuperMimicRunner(env, cfg, TASK, registry_name=None, device=device)
        if prior is None:
            initialization = install_recovery_training(runner, args.teacher, model_warmup_ticks=args.warmup_ticks)
            previous_elapsed = 0.
            model_updates = policy_updates = 0
        else:
            initialization = prior["initialization"]
            _restore_training(runner, prior, ratio)
            previous_elapsed = prior["progress"]["elapsed_s"]
            model_updates = prior["progress"]["model_updates"]
            policy_updates = prior["progress"]["policy_updates"]
            del prior
        _json(args.run / "config.json", {"task_id": TASK, "runner_cfg": asdict(cfg),
                                         "fingerprint": fingerprint, "initialization": initialization,
                                         "stationary_velocity_fields": list(VELOCITY_FIELDS),
                                         "resume": None if args.resume is None else _file_record(args.resume)})
        env.reset()
        runner._seed_sim_history()
        tick = env.unwrapped.common_step_counter
        last_saved_tick = None
        metrics = {}

        def progress():
            return {"iteration": tick, "physical_steps": tick * args.num_envs,
                    "imagined_steps": policy_updates * cfg.policy.batch_size * cfg.policy.horizon * cfg.policy.num_batches,
                    "elapsed_s": previous_elapsed + time.monotonic() - start, "model_updates": model_updates,
                    "policy_updates": policy_updates}

        with (args.run / "metrics.jsonl").open("x", buffering=1) as log:
            while tick < args.iterations and not stop_due():
                runner.step()
                tick += 1
                for _ in range(ratio(tick - 1)):
                    if runner.replay_buffer.num_transitions < cfg.wm.horizon:
                        continue
                    batches = (runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
                               for _ in range(cfg.wm.num_batches))
                    metrics.update(runner.world_model_learner.update(batches))
                    model_updates += 1
                    if tick >= args.warmup_ticks:
                        metrics.update(runner.policy_learner.update())
                        policy_updates += 1
                if tick == 1 or tick % args.log_every == 0 or tick == args.iterations or stop_due():
                    row = {**progress(), **{key: float(value) for key, value in metrics.items()}}
                    logger = runner.logger
                    if logger.rewbuffer:
                        row.update(real_mean_episode_return=mean(logger.rewbuffer),
                                   real_mean_episode_ticks=mean(logger.lenbuffer))
                    logger.ep_extras.clear()
                    line = json.dumps(row, allow_nan=False)
                    log.write(line + "\n")
                    print(line, flush=True)
                if tick % args.snapshot_every == 0:
                    _save_training(args, runner, initialization, fingerprint, progress(), ratio)
                    last_saved_tick = tick
        if tick != last_saved_tick:
            _save_training(args, runner, initialization, fingerprint, progress(), ratio)
        print(json.dumps({"completed_tick": tick, "stop_reason": "limit" if tick == args.iterations
                          else "signal" if stop else "deadline"}), flush=True)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


class _Capture:
    def __init__(self, env, controller, record):
        self.task = reference(env)
        self.origins = env.scene.env_origins
        self.controller = controller
        self.record = record
        self.sensors = []
        self.poses, self.commands, self.frames, self.actions, self.weights = [], [], [], [], []

    def snapshot(self):
        task = self.task
        data = task.robot.data
        pos, quat = data.root_link_pos_w - self.origins, data.root_link_quat_w
        self.sensors.append(torch.cat((pos, quat, data.root_link_lin_vel_w), dim=-1))
        if self.record:
            self.poses.append(torch.cat((pos, quat, data.joint_pos), dim=-1))
            frame = task.track_frame.clone()
            target = task.tracking.states[frame]
            target[:, :2] += task.xy - self.origins[:, :2]
            self.commands.append(torch.cat((target[:, :7], target[:, 13:42]), dim=-1))
            self.frames.append(frame)

    def routing(self, obs):
        self.snapshot()
        action, weights = self.controller.routing(obs)
        if self.record:
            self.actions.append(action)
        if weights is not None:
            self.weights.append(weights)
        return action, weights


def _rise_summary(sensors, steps):
    pos, quat, velocities = sensors.split((3, 4, 3), dim=-1)
    up = 1.0 - 2.0 * quat[..., 1:3].square().sum(-1)
    steady = standing(pos.flatten(0, 1), up.flatten(), velocities.flatten(0, 1)).unflatten(0, pos.shape[:2])
    fell = falling(pos.flatten(0, 1), up.flatten()).unflatten(0, pos.shape[:2])
    steady = steady[1:]  # Only samples after executing control.
    step_numbers = torch.arange(1, steps + 1, device=sensors.device)[:, None]
    full = {}
    for ticks in (FPS // 2, FPS, 2 * FPS):
        if steps < ticks:
            full[ticks] = torch.full((sensors.shape[1],), -1, device=sensors.device)
            continue
        contains = steady.unfold(0, ticks, 1).all(-1)
        endings = step_numbers[ticks - 1:].expand_as(contains)
        first = torch.where(contains, endings, steps + 1).min(0).values
        full[ticks] = torch.where(first <= steps, first, -1)
    first = full[FPS // 2]
    fell_after = (fell[1:] & (first >= 0) & (step_numbers > first)).any(0)
    final_hold = steady[-FPS // 2:].all(0) & (steps >= FPS // 2)
    return {"stand_step": first, "first_1s_stand_step": full[FPS], "first_2s_stand_step": full[2 * FPS],
            "held_final_0p5s": final_hold, "refell_after_standing": fell_after,
            "peak_pelvis_height_m": pos[..., 2].max(0).values}


def _gate_summary(sensors, weights, active):
    pos, quat, velocity = sensors[:-1].flatten(0, 1).split((3, 4, 3), dim=-1)
    up = 1.0 - 2.0 * quat[:, 1:3].square().sum(-1)
    recovery = weights[..., 1].flatten()
    result = {}
    for pose, mask in (("fallen", falling(pos, up)), ("upright", standing(pos, up, velocity))):
        values = recovery[mask & active.flatten()]
        result[pose] = {"control_frames": len(values),
                        "mean_recovery_weight": float(values.mean()) if len(values) else None,
                        "recovery_dominant_frames": int((values >= 0.5).sum())}
    return result


def _record(path, cap, best, result, mode, model):
    task = cap.task
    steps = result["steps"]
    selected = list(range(0, steps + 1, 2))
    if selected[-1] != steps:
        selected.append(steps)
    poses = torch.stack(cap.poses)[selected, best].cpu().numpy()
    if mode == "expert":
        offsets = torch.as_tensor(selected, device=task.rec_start.device)
        frames = (task.rec_start[best] + offsets).clamp_max(task.rec_end[best])
        ref = task.recovery.states[frames]
        target = torch.cat((ref[:, :7], ref[:, 13:42]), dim=-1).cpu().numpy()
    else:
        frames = torch.stack(cap.frames)[selected, best]
        target = torch.stack(cap.commands)[selected, best].cpu().numpy()
    entry = result["episodes"][best].copy()
    if mode == "expert":
        entry.update(clip=entry["fallen_clip"], standing_step=entry["stand_step"],
                     alignment_step=-1, resumption_step=-1, success=entry["stand_step"] >= 0)
    metadata = {"version": 1, "environment": "nominal mjlab Unitree G1", "case": result["case"],
                "seed": result["seed"], "batch_size": result["trials"], "control_hz": FPS,
                "joint_names": list(task.robot.joint_names), "action_joint_names": list(POLICY_JOINTS),
                "episode": entry, "push": None, "model": model}
    weights = {} if not cap.weights else {"gate_weights": torch.stack(cap.weights)[:, best].cpu().numpy()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), steps=selected, qpos=poses,
                            reference_qpos=target, command_frames=frames.cpu().numpy(),
                            policy_actions=torch.stack(cap.actions)[:, best].cpu().numpy(),
                            action_steps=np.arange(steps), **weights)
    temp.replace(path)
    result["rollout_recording"] = {"path": str(path.resolve()), "trial": best, "samples": len(selected)}


def _load_policy(env, observations, args, *, blended):
    checkpoint = torch.load(args.recovery, map_location="cpu", weights_only=True)
    model = {"weights": "local_recovery", "checkpoint": str(args.recovery.resolve()), "iteration": checkpoint["iteration"],
             "recovery": _file_record(args.recovery), "initialization": checkpoint["initialization"],
             "recovery_actor_inputs": checkpoint["actor_inputs"]}
    del checkpoint
    controller = load_recovery_deployment(env, args.recovery, official_src=args.official_src)
    if not blended:
        return controller, model

    from stablemimic.causal_policy import CausalTrackingExpert
    from stablemimic.causal_state import CausalState
    from stablemimic.native_teacher import NativeTeacher

    native = NativeTeacher.from_checkpoint(env, args.tracker, official_src=args.official_src)
    native_inputs = native.provenance.get("actor_inputs", {})
    if native_inputs.get("goal") != "current_repeated" or native_inputs.get("fixed_root_height") is None:
        raise ValueError("Blending requires a deployment-compatible current-goal tracking actor")
    nominal = CausalTrackingExpert(CausalState.from_env(env), native.actor, reference(env).to_policy,
                                    fixed_height=native_inputs["fixed_root_height"])
    gate = _actor(observations, env.device)
    _load_actor(gate, args.gate)
    controller = RecoveryMixture(nominal, controller, gate).eval().requires_grad_(False)
    model.update(nominal=_file_record(args.tracker), gate=_file_record(args.gate), nominal_actor_inputs=native_inputs)
    return controller, model


@torch.inference_mode()
def assess(args):
    if (args.mode == "expert" and args.case != "static") or (args.mode == "blended" and not (args.tracker and args.gate)):
        raise ValueError("Expert-only evaluation uses static starts. Blending requires a tracker and local gate.")
    if args.steps < 1 or args.sample_tracking_phase and args.case != "tracking":
        raise ValueError("Choose positive steps and optionally sample an ordinary tracking phase")
    if args.output.exists() or args.record and args.record.exists():
        raise FileExistsError("Choose unused evaluation output paths")
    if args.record and (args.record.suffix != ".npz" or args.record.resolve() == args.output.resolve()):
        raise ValueError("Use a separate .npz rollout recording")
    motions, recovery = _paths(args.data, args.motion, False, recovery_required=args.case == "static")
    count = RECOVERY_CLIPS if args.case == "static" else len(motions)
    if args.case == "static" and len(recovery) != count:
        raise ValueError("Static recovery evaluates each of the 92 prepared ground poses once")
    if args.record_trial is not None and (not args.record or not 0 <= args.record_trial < count):
        raise ValueError("Choose a trial indexing the recorded evaluation")
    env = make_env(motions, recovery, num_envs=count, device=args.device, seed=args.seed,
                   mode=args.case, evaluation=True, variant="paper")
    try:
        obs, _ = env.reset()
        controller, model = _load_policy(env, obs, args, blended=args.mode == "blended")
        capture = _Capture(env, controller, bool(args.record))
        result = evaluate(env, capture, args.case, steps=args.steps, seed=args.seed,
                          sample_tracking_phase=args.sample_tracking_phase)
        capture.snapshot()
        result.update(model=model, mode=args.mode, recovery_clips_loaded_for_reset=len(recovery),
                      in_distribution_static_starts=args.case == "static",
                      external_forces=False, physical_hold_definition="Pelvis >=0.64m, tilt <=28deg, |vz| <0.35m/s")
        sensors = torch.stack(capture.sensors)
        if capture.weights:
            lengths = (torch.full((count,), args.steps, device=args.device) if args.case == "static" else
                       torch.as_tensor([row["final_command_frame"] - row["initial_command_frame"]
                                        for row in result["episodes"]], device=args.device))
            active = torch.arange(args.steps, device=args.device)[:, None] < lengths
            result["gate_by_physical_pose"] = _gate_summary(sensors, torch.stack(capture.weights), active)
        if args.case == "static":
            stats = _rise_summary(sensors, args.steps)
            if not torch.isfinite(stats["peak_pelvis_height_m"]).all():
                raise FloatingPointError("A physical rollout diverged")
            result["physical_recovery"] = {
                "stood_0p5s": int((stats["stand_step"] >= 0).sum()),
                "stood_1s": int((stats["first_1s_stand_step"] >= 0).sum()),
                "stood_2s": int((stats["first_2s_stand_step"] >= 0).sum()),
                "held_final_0p5s": int(stats["held_final_0p5s"].sum()),
                "refell_after_standing": int(stats["refell_after_standing"].sum()),
                "peak_pelvis_height_mean_m": float(stats["peak_pelvis_height_m"].mean()),
                "first_stand_step": min((v for v in stats["stand_step"].tolist() if v >= 0), default=None),
            }
            task = capture.task
            rec_name_ids = task.recovery.clip_id[task.rec_start].tolist()
            for index, episode in enumerate(result["episodes"]):
                episode.update(fallen_clip=task.recovery.names[rec_name_ids[index]],
                               **{key: values[index].item() for key, values in stats.items()})
        else:
            stats = None
        if args.record:
            chosen = args.record_trial
            if chosen is None:
                trials = result["episodes"]
                if args.case == "static":
                    # Prefer a real command resumption, then a sustained rise.
                    chosen = min(range(count), key=lambda index: (
                        not trials[index]["success"], trials[index]["first_1s_stand_step"] < 0,
                        trials[index]["stand_step"] < 0,
                        trials[index]["stand_step"] if trials[index]["stand_step"] >= 0 else args.steps,
                        -trials[index]["peak_pelvis_height_m"],
                    ))
                else:
                    chosen = max(range(count), key=lambda index: trials[index]["tracking_errors"]["mpbpe_mm"] or 0.)
            _record(args.record, capture, chosen, result, args.mode, model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _json(args.output, result)
        print(json.dumps({key: result[key] for key in
                          ("mode", "case", "trials", "first_stood", "first_resumed", "peak_pelvis_height_mean_m")}), flush=True)
        if stats is not None:
            print(json.dumps(result["physical_recovery"]), flush=True)
    finally:
        env.close()


def export(args):
    from stablemimic.runtime import OnnxRuntimeActor

    output = args.output.resolve()
    report = output.with_suffix(".verification.json")
    archive = output.with_suffix(".probes.npz")
    if output.suffix != ".onnx" or any(path.exists() for path in (output, report, archive)):
        raise ValueError("Choose an unused .onnx output and adjacent verification paths")
    motions, recovery = _paths(args.data, "all", False)
    if len(recovery) != RECOVERY_CLIPS:
        raise ValueError("Export verification requires the 92 real static reset poses")
    env = make_env(motions, recovery, num_envs=RECOVERY_CLIPS, device="cpu", seed=args.seed,
                   mode="static", evaluation=True, variant="paper")
    actor_rows, gate_rows, frames = [], [], []
    sample_steps = (0, 21, 40, 56, 81, 110)
    trials = (0, 14, 82)
    try:
        with torch.no_grad():
            obs, _ = env.reset()
            policy, model = _load_policy(env, obs, args, blended=True)
            task = reference(env)
            getter = task.robot.data
            for step in range(sample_steps[-1] + 1):
                if step in sample_steps:
                    actor_rows.append(obs["actor"][list(trials)].clone())
                    gate_rows.append(obs["gate"][list(trials)].clone())
                    position = getter.root_link_pos_w - env.scene.env_origins
                    up = 1. - 2. * getter.root_link_quat_w[:, 1:3].square().sum(-1)
                    fallen = falling(position, up)
                    upright = standing(position, up, getter.root_link_lin_vel_w)
                    frames.extend({"trial": trial, "step": step, "height_m": float(position[trial, 2]),
                                   "fallen": bool(fallen[trial]), "upright": bool(upright[trial])} for trial in trials)
                if step < sample_steps[-1]:
                    action, _ = policy.routing(obs)
                    obs, _, terminal, timeout, _ = env.step(action)
                    if (terminal | timeout).any():
                        raise RuntimeError("An export verification rollout reset unexpectedly")
    finally:
        env.close()
    inputs = {"actor": torch.cat(actor_rows), "gate": torch.cat(gate_rows)}
    size = len(frames)
    with torch.no_grad():
        expected = policy.routing(inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    provenance = {**model, "architecture": "causal_gencoord_with_native_recovery_and_local_gate",
                  "joint_names": list(POLICY_JOINTS), "control_hz": FPS, "history": 4,
                  "task": "mjlab G1 StableMimic", "probe_motion_manifest": _file_record(args.data / "manifest.json")}
    with TemporaryDirectory(prefix=".recovery-onnx-", dir=output.parent) as directory:
        candidate = Path(directory) / output.name
        first = tuple(value[:1] for value in inputs.values())
        _export_graph(policy, first, provenance, candidate)
        with OnnxRuntimeActor(candidate, args.onnx_runtime) as runtime:
            actual = runtime.routing(inputs)
            for result, prediction in zip(actual, expected, strict=True):
                torch.testing.assert_close(result, prediction, atol=2e-5, rtol=2e-5)
            verification = {"model": provenance, "onnx": str(output), "onnx_sha256": _file_record(candidate)["sha256"],
                            "provider": runtime.info["providers"], "ort_version": runtime.info["version"],
                            "io": {"policy": runtime.info["inputs"][0], "gate": runtime.info["inputs"][1],
                                   "action": runtime.info["outputs"][0], "gate_weights": runtime.info["outputs"][1]},
                            "physical_frames": size, "test_seed": args.seed, "samples": frames,
                            "max_action_error": float((actual[0] - expected[0]).abs().max()),
                            "max_gate_error": float((actual[1] - expected[1]).abs().max())}
        tests = Path(directory) / archive.name
        np.savez_compressed(tests, policy=inputs["actor"].numpy(), gate=inputs["gate"].numpy(),
                            action=expected[0].numpy(), gate_weights=expected[1].numpy())
        verification_path = Path(directory) / report.name
        _json(verification_path, verification)
        output.hardlink_to(candidate)
        archive.hardlink_to(tests)
        report.hardlink_to(verification_path)
    print(json.dumps({key: verification[key] for key in ("onnx", "physical_frames", "max_action_error", "max_gate_error")}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training, evaluation = commands.add_parser("train"), commands.add_parser("eval")
    exporting = commands.add_parser("export")
    for subparser in (training, evaluation, exporting):
        subparser.add_argument("--data", type=Path, default=DATA)
        subparser.add_argument("--official-src", type=Path, default=DEFAULT_OFFICIAL)
    training.add_argument("--run", type=Path, required=True)
    source = training.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path, help="Local GenCoord tracking run trained from scratch")
    source.add_argument("--resume", type=Path, help="Resume a training_latest.pt bundle with fresh physical episodes")
    training.add_argument("--device", default="cuda:0")
    training.add_argument("--seed", type=int, default=463128)
    training.add_argument("--iterations", type=int, default=4000)
    training.add_argument("--num-envs", type=int, default=1024)
    training.add_argument("--batch-size", type=int, default=512)
    training.add_argument("--width", type=int, default=1024)
    training.add_argument("--buffer-size", type=int, default=256)
    training.add_argument("--hold-steps", type=int, default=FPS)
    training.add_argument("--static-fraction", type=float, default=0.5)
    training.add_argument("--warmup-ticks", type=int, default=256)
    training.add_argument("--wm-batches", type=int, default=4)
    training.add_argument("--wm-horizon", type=int, default=8)
    training.add_argument("--policy-horizon", type=int, default=32)
    training.add_argument("--replay-ratio", type=int, default=16)
    training.add_argument("--snapshot-every", type=int, default=500)
    training.add_argument("--log-every", type=int, default=100)
    training.add_argument("--stop-at", type=_time_limit, help="Stop at the next safe boundary after this ISO wall time")
    training.set_defaults(run_func=train)
    evaluation.add_argument("--recovery", type=Path, required=True)
    evaluation.add_argument("--mode", choices=("expert", "blended"), default="expert")
    evaluation.add_argument("--case", choices=("static", "tracking"), default="static")
    evaluation.add_argument("--tracker", type=Path)
    evaluation.add_argument("--gate", type=Path)
    evaluation.add_argument("--motion", default="dance1_subject2")
    evaluation.add_argument("--device", default="cpu")
    evaluation.add_argument("--seed", type=int, default=85419)
    evaluation.add_argument("--steps", type=int, default=500)
    evaluation.add_argument("--sample-tracking-phase", action="store_true")
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--record", type=Path)
    evaluation.add_argument("--record-trial", type=int)
    evaluation.set_defaults(run_func=assess)
    exporting.add_argument("--recovery", type=Path, required=True)
    exporting.add_argument("--tracker", type=Path, required=True)
    exporting.add_argument("--gate", type=Path, required=True)
    exporting.add_argument("--output", type=Path, required=True)
    exporting.add_argument("--onnx-runtime", default="/usr/bin/python3", help="Interpreter with the CPU ONNX Runtime")
    exporting.add_argument("--seed", type=int, default=85419)
    exporting.set_defaults(run_func=export)
    args = parser.parse_args()
    args.run_func(args)
