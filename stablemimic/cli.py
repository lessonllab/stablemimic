"""Train, resume, benchmark, and export the StableMimic mjlab task."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from rsl_rl.algorithms import PPO

from stablemimic.motions import prepare
from stablemimic.policy import (
    ACTOR_SIZE, GATE_SIZE, DeploymentActor, GatedActor, SingleMLPActor, StablePPO, initialize_from_onnx,
)
from stablemimic.task import POLICY_JOINTS, make_env, reference
from stablemimic.vec_env import StableMimicVecEnvWrapper


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "motion_data_npz/stablemimic_v1"
LAFAN = Path("/home/ljc/superamp/data/lafan1_g1_50hz")
EXTENDED_DATA = ROOT / "motion_data_npz/stablemimic_locomotion_v1"
EXTENDED_SPLITS = ("train", "seen-dance", "seen-locomotion", "unseen-locomotion")


def _paths(data: Path, motion: str, raw: bool, *, recovery_required: bool = True) -> tuple[list[str], list[str]]:
    if not (data / "manifest.json").is_file():
        raise FileNotFoundError(f"Run prepare first. No manifest under {data}")
    if motion in EXTENDED_SPLITS:
        from stablemimic.locomotion import motion_files

        commands = [Path(p) for p in motion_files(data, motion)]
    elif motion == "all":
        commands = sorted((data / "tracking").glob("dance*.npz"))
    elif motion == "umr":
        commands = [data / "umr/dance1_subject2.npz"]
    else:
        if Path(motion).name != motion:
            raise ValueError("Give the name of a prepared tracking motion")
        commands = [data / "tracking" / f"{motion.removesuffix('.npz')}.npz"]
    recovery = sorted((data / ("recovery_raw" if raw else "recovery")).glob("*.npz")) if recovery_required else []
    if not (commands and (recovery or not recovery_required) and all(path.is_file() for path in commands)):
        raise FileNotFoundError("An input motion library is absent")
    return list(map(str, commands)), list(map(str, recovery))


def _prepare_locomotion(args):
    from stablemimic.locomotion import prepare_dataset

    result = prepare_dataset(args.base, args.source, args.output)
    print(json.dumps({k: len(v) for k, v in result["splits"].items()}))


def _config(args):
    cfg = asdict(unitree_g1_tracking_ppo_runner_cfg())
    cfg["obs_groups"] = {"actor": ["actor", "gate"], "critic": ["critic"]}
    for role in ("actor", "critic"):
        for option in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            cfg[role].pop(option)
    if args.architecture == "single-mlp":
        cfg["actor"]["class_name"] = "stablemimic.policy:SingleMLPActor"
        cfg["actor"]["hidden_dims"] = (1024, 512, 256)
    else:
        cfg["actor"]["class_name"] = "stablemimic.policy:GatedActor"
        cfg["actor"]["gate_temperature"] = args.gate_temperature
    cfg["actor"]["distribution_cfg"]["init_std"] = args.std
    cfg["algorithm"].update(class_name="stablemimic.policy:StablePPO", entropy_coef=args.entropy_coef,
                            learning_rate=args.learning_rate, use_mixed_precision=args.bf16)
    cfg["multi_gpu"] = None
    return cfg


def _actor(observations, device: str, *, architecture: str = "moe", gate_temperature: float = 1.0):
    if architecture == "single-mlp":
        return SingleMLPActor(observations, {"actor": ["actor", "gate"]}, "actor", 29,
                              (1024, 512, 256), obs_normalization=True,
                              distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3,
                                                "std_type": "scalar"}).to(device)
    return GatedActor(observations, {"actor": ["actor", "gate"]}, "actor", 29,
                      (512, 256, 128), obs_normalization=True, gate_temperature=gate_temperature,
                      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3,
                                        "std_type": "scalar"}).to(device)


def _load_actor(actor: GatedActor | SingleMLPActor, checkpoint: Path):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor.load_state_dict(saved["actor_state_dict"])
    actor.obs_normalizer.eps = saved["normalizer_eps"]
    actor.freeze_normalizer = saved["normalizer_frozen"]
    return saved


def _json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def train(args):
    setup_start = time.monotonic()
    deadline = None
    if args.stop_at:
        end = datetime.fromisoformat(args.stop_at)
        if end.utcoffset() is None or end.timestamp() <= time.time():
            raise ValueError("Use a future, timezone-qualified --stop-at timestamp")
        deadline = end.timestamp()
    if args.num_envs < 4 or args.num_envs % 4:
        raise ValueError("Use at least 4 environments and a multiple of 4")
    data = args.data.resolve()
    if args.motion == "unseen-locomotion":
        raise ValueError("The held-out action families are reserved for benchmarking")
    groups = ()
    if args.inherit_optimizer and not args.initialize_checkpoint:
        raise ValueError("Optimizer transfer requires --initialize-checkpoint")
    if args.matched_tracking:
        from stablemimic.locomotion import training_group_index

        if (args.motion != "train" or args.mode != "tracking" or args.tune_recovery_only
                or not (args.initialize_checkpoint or args.resume)):
            raise ValueError("Matched tracking uses --motion train --mode tracking and a local checkpoint")
        groups = tuple(training_group_index(data))
    reference_overrides = {}
    if args.beyondmimic_tracking:
        from stablemimic.beyondmimic_tracking import BeyondMimicReferenceCfg

        if not args.matched_tracking or args.variant != "paper":
            raise ValueError("BeyondMimic requires --matched-tracking --variant paper")
        if args.live_falls or args.push_curriculum or args.pelvis_assist:
            raise ValueError("BeyondMimic uses nominal tracking without pushes or assistance")
        reference_overrides["reference_cfg_class"] = BeyondMimicReferenceCfg
    training_files, rec_files = _paths(data, args.motion, args.raw_recovery)
    env = make_env(training_files, rec_files, num_envs=args.num_envs, device=args.device, seed=args.seed,
                   mode=args.mode, variant=args.variant, live_falls=args.live_falls or args.push_curriculum,
                   compile_rewards=args.compile_rewards, push_curriculum=args.push_curriculum,
                   grounded_resets=args.grounded_resets, reverse_curriculum=args.reverse_curriculum,
                   stationary_recovery_tail=args.stationary_recovery_tail, pelvis_assist=args.pelvis_assist,
                   matched_tracking=args.matched_tracking,
                   strict_tracking_termination=not args.no_strict_tracking_termination,
                   sampling_groups=groups,
                   tracking_episode_steps=args.tracking_episode_steps,
                   tracking_sample_fraction=args.tracking_sample_fraction, **reference_overrides)
    wrapper = StableMimicVecEnvWrapper(env, mask_terminal_timeouts=args.mask_terminal_timeouts)
    obs = wrapper.get_observations()
    cfg = _config(args)
    alg: StablePPO = PPO.construct_algorithm(obs, wrapper, cfg, args.device)
    alg.max_learning_rate = max(args.learning_rate, 1e-2)
    command = reference(env)
    failure_sampler = command.failure_sampler if args.beyondmimic_tracking else None
    iteration = 0
    initialized = None
    fingerprint = {"manifest_sha256": hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest(),
                   "motion": args.motion, "variant": args.variant, "raw_recovery": args.raw_recovery,
                   "mode": args.mode, "live_falls": args.live_falls or args.push_curriculum,
                   "push_curriculum": args.push_curriculum, "tune_recovery_only": args.tune_recovery_only,
                   "grounded_resets": args.grounded_resets, "reverse_curriculum": args.reverse_curriculum,
                   "stationary_recovery_tail": args.stationary_recovery_tail,
                   "mask_terminal_timeouts": args.mask_terminal_timeouts, "pelvis_assist": args.pelvis_assist,
                   "matched_tracking": args.matched_tracking, "architecture": args.architecture,
                   "gate_temperature": args.gate_temperature,
                   "strict_tracking_termination": not args.no_strict_tracking_termination}
    if args.matched_tracking:
        fingerprint.update(tracking_episode_steps=args.tracking_episode_steps,
                           tracking_sample_fraction=args.tracking_sample_fraction)
    if failure_sampler is not None:
        fingerprint["beyondmimic_tracking"] = True
    if args.resume:
        saved = _load_actor(alg.actor, args.resume)
        defaults = {"push_curriculum": False, "tune_recovery_only": False, "grounded_resets": False,
                    "reverse_curriculum": False, "stationary_recovery_tail": False,
                    "mask_terminal_timeouts": False, "pelvis_assist": False, "matched_tracking": False,
                    "architecture": "moe", "gate_temperature": 1.0, "strict_tracking_termination": True}
        if saved["fingerprint"].get("matched_tracking"):
            defaults.update(tracking_episode_steps=72, tracking_sample_fraction=0.70)
        if {**defaults, **saved["fingerprint"]} != fingerprint:
            raise ValueError("Resume requires the same motion library, reset mode, and reward variant")
        alg.load(saved, None, strict=True)
        command.failure_count.copy_(saved["failure_count"])
        if command.tracking_sampler is not None and "tracking_sampler_state" in saved:
            command.tracking_sampler.load_state_dict(saved["tracking_sampler_state"])
        if command.recovery_sampler is not None and "recovery_sampler_state" in saved:
            command.recovery_sampler.load_state_dict(saved["recovery_sampler_state"])
        if command.curriculum is not None:
            command.curriculum.load_state_dict(saved["reverse_curriculum_state"])
        if command.pelvis_assist is not None:
            command.pelvis_assist.load_state_dict(saved["pelvis_assist_state"])
        if failure_sampler is not None:
            failure_sampler.load_state_dict(saved["beyondmimic_sampling_state"])
        if command.curriculum is not None or command.pelvis_assist is not None or failure_sampler is not None:
            obs, _ = wrapper.reset()
        iteration = saved["iteration"]
        initialized = saved["initialization"]
    elif args.initialize_onnx:
        if args.architecture != "moe":
            raise ValueError("ONNX 初始化仅支持 MoE 架构")
        initialize_from_onnx(alg.actor, args.initialize_onnx)
        initialized = {"onnx": str(args.initialize_onnx.resolve()),
                       "sha256": hashlib.sha256(args.initialize_onnx.read_bytes()).hexdigest()}
    elif args.initialize_checkpoint:
        saved = _load_actor(alg.actor, args.initialize_checkpoint)
        alg.load(saved, {"critic": True, "optimizer": args.inherit_optimizer}, strict=True)
        initialized = {"checkpoint": str(args.initialize_checkpoint.resolve()), "iteration": saved["iteration"],
                       "parent_initialization": saved["initialization"], "inherited_optimizer": args.inherit_optimizer,
                       "sha256": hashlib.sha256(args.initialize_checkpoint.read_bytes()).hexdigest()}
    if args.matched_tracking:
        alg.actor.freeze_normalizer = True
        if isinstance(alg.actor, GatedActor):
            alg.actor.mlp.gate.requires_grad_(False)
            alg.actor.mlp.experts[1].requires_grad_(False)
        alg.actor.distribution.requires_grad_(False)
    if args.tune_recovery_only:
        if not isinstance(alg.actor, GatedActor) or not (args.initialize_onnx or args.initialize_checkpoint or args.resume):
            raise ValueError("Recovery-expert fine-tuning requires a pretrained MoE actor")
        alg.actor.freeze_normalizer = True
        alg.actor.mlp.experts[0].requires_grad_(False)
        alg.actor.mlp.gate.requires_grad_(False)
    if args.iterations <= iteration:
        raise ValueError("Requested total iterations do not exceed the checkpoint")

    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    _json(run / "config.json", {"options": {key: str(value) if isinstance(value, Path) else value
                                         for key, value in vars(args).items() if key != "func"},
                                "motion": fingerprint, "initialization": initialized,
                                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                  for p in Path(__file__).parent.glob("*.py")}})
    stopping = threading.Event()
    previous_handlers = {sig: signal.signal(sig, lambda *_: stopping.set()) for sig in (signal.SIGINT, signal.SIGTERM)}

    def save():
        to_save = alg.save()
        to_save.update(iteration=iteration, iter=iteration, fingerprint=fingerprint, initialization=initialized,
                       normalizer_eps=alg.actor.obs_normalizer.eps, normalizer_frozen=alg.actor.freeze_normalizer,
                       failure_count=command.failure_count.detach().cpu())
        if command.tracking_sampler is not None:
            to_save["tracking_sampler_state"] = command.tracking_sampler.state_dict()
        if command.recovery_sampler is not None:
            to_save["recovery_sampler_state"] = command.recovery_sampler.state_dict()
        if command.curriculum is not None:
            to_save["reverse_curriculum_state"] = command.curriculum.state_dict()
        if command.pelvis_assist is not None:
            to_save["pelvis_assist_state"] = command.pelvis_assist.state_dict()
        if failure_sampler is not None:
            to_save["beyondmimic_sampling_state"] = failure_sampler.state_dict()
        temporary = run / "latest.pt.tmp"
        torch.save(to_save, temporary)
        temporary.replace(run / "latest.pt")
        if args.snapshot_every and iteration % args.snapshot_every == 0:
            snapshot = run / f"model_{iteration}.pt"
            if not snapshot.exists():
                snapshot.hardlink_to(run / "latest.pt")

    alg.train_mode()
    start = time.monotonic()
    initial_iteration = iteration
    try:
        with (run / "metrics.jsonl").open("x", buffering=1) as metrics:
            while (iteration < args.iterations and not stopping.is_set()
                   and (deadline is None or time.time() < deadline)):
                begin = time.monotonic()
                stats = torch.zeros(4, device=args.device)
                with torch.inference_mode():
                    for _ in range(cfg["num_steps_per_env"]):
                        actions = alg.act(obs)
                        obs, rewards, done, extras = wrapper.step(actions)
                        alg.process_env_step(obs, rewards, done, extras)
                        stats += torch.stack((rewards.mean(), done.float().mean(),
                                              (command.stage == 1).float().mean(), (command.stage == 2).float().mean()))
                    alg.compute_returns(obs)
                detail = alg.update()
                if command.curriculum is not None:
                    detail.update(command.curriculum.advance())
                if command.pelvis_assist is not None:
                    detail.update(command.pelvis_assist.advance())
                if failure_sampler is not None:
                    detail.update(failure_sampler.metrics())
                iteration += 1
                reward, done_rate, rec_rate, transition_rate = (stats / cfg["num_steps_per_env"]).tolist()
                record = {"iteration": iteration, "reward": reward, "done_rate": done_rate, "recovery_fraction": rec_rate,
                          "transition_fraction": transition_rate, "learning_rate": alg.learning_rate,
                          "seconds": time.monotonic() - begin, "elapsed_s": time.monotonic() - setup_start,
                          "physical_steps": (iteration - initial_iteration) * args.num_envs * cfg["num_steps_per_env"],
                          "imagined_steps": 0, **detail}
                metrics.write(json.dumps(record, allow_nan=False) + "\n")
                if iteration % args.log_every == 0 or iteration == 1:
                    print(json.dumps(record), flush=True)
                if iteration % args.save_every == 0:
                    save()
            save()
    finally:
        for key, handler in previous_handlers.items():
            signal.signal(key, handler)
        env.close()
    print(f"Saved update {iteration} in {run} after {time.monotonic() - start:.1f} s", flush=True)


def _runtime_provenance(actor, path: Path) -> dict:
    info = actor.info
    if info["inputs"] != [ACTOR_SIZE, GATE_SIZE] or info["outputs"] != [len(POLICY_JOINTS), 2]:
        raise ValueError("ONNX graph tensor widths differ from the StableMimic task")
    metadata = info["model_metadata"]
    interface = json.loads(metadata.get("stablemimic.mujoco.v1", "{}"))
    if tuple(interface.get("joint_names", ())) != POLICY_JOINTS:
        raise ValueError("The ONNX joint order differs from this task")
    training = metadata.get("stablemimic.mjlab.v1")
    provenance = {
        "onnx": str(path.resolve()), "model_name": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "weights": "local_export" if training else "public", "inference_backend": "onnxruntime",
        "onnxruntime": {"version": info["version"], "providers": info["providers"],
                        "graph_batch_size": info["fixed_batch_size"]},
    }
    if training:
        training = json.loads(training)
        provenance["training"] = training
        provenance.update({key: training[key] for key in ("recovery_command_radius_m", "neutral_recovery_arms")
                           if key in training})
    return provenance


def _torch_benchmark_actor(args, observations):
    embedded_radius = None
    embedded_neutral_arms = False
    nominal_joint_positions = None
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        fp = saved.get("fingerprint", {})
        arch = fp.get("architecture", "moe")
        tau = fp.get("gate_temperature", 1.0)
        actor = _actor(observations, args.device, architecture=arch, gate_temperature=tau).eval()
        actor.load_state_dict(saved["actor_state_dict"])
        actor.obs_normalizer.eps = saved["normalizer_eps"]
        actor.freeze_normalizer = saved["normalizer_frozen"]
        provenance = {"checkpoint": str(args.checkpoint.resolve()), "iteration": saved["iteration"],
                      "initialization": saved["initialization"], "weights": "local_checkpoint",
                      "architecture": arch}
    else:
        actor = _actor(observations, args.device).eval()
        metadata = initialize_from_onnx(actor, args.onnx)
        nominal_joint_positions = metadata["nominal_joint_positions"]
        provenance = {"onnx": str(args.onnx.resolve()),
                      "sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
                      "weights": "local_export" if "training" in metadata else "public"}
        if "training" in metadata:
            provenance["training"] = metadata["training"]
            embedded_radius = metadata["training"].get("recovery_command_radius_m")
            embedded_neutral_arms = metadata["training"].get("neutral_recovery_arms", False)
    radius = args.recovery_command_radius
    if radius is not None or embedded_radius is not None:
        actor.set_recovery_command_radius(embedded_radius if radius is None else radius)
    if args.neutral_recovery_arms or embedded_neutral_arms:
        actor.set_neutral_recovery_arms(True, nominal_joint_positions=nominal_joint_positions)
    if actor.recovery_command_radius is not None:
        provenance["recovery_command_radius_m"] = actor.recovery_command_radius
    if actor.neutral_recovery_arms:
        provenance["neutral_recovery_arms"] = True
    return actor, provenance


def benchmark(args):
    from stablemimic.benchmark import evaluate
    if (args.causal_encoder or args.recovery_checkpoint) and not args.causal_native:
        raise ValueError("Use a causal native tracker with an encoder or recovery partner")
    if args.causal_native and not args.recovery_checkpoint and args.case != "tracking":
        raise ValueError("The tracking expert alone has no recovery policy")
    if args.native_teacher and (args.case != "tracking" or args.neutral_recovery_arms or args.recovery_command_radius):
        raise ValueError("Use the native motion teacher in unforced tracking evaluations")

    if args.onnx_runtime is not None:
        if args.onnx is None:
            raise ValueError("--onnx-runtime requires --onnx")
        if args.recovery_command_radius is not None or args.neutral_recovery_arms:
            raise ValueError("ONNX Runtime uses graph settings. Omit recovery overrides or export a configured graph.")
    data = args.data.resolve()
    training_files, rec_files = _paths(data, args.motion, args.raw_recovery,
                                      recovery_required=args.case == "static")
    num_envs = len(training_files) if args.case == "tracking" else args.num_envs
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    record_path = args.record_rollout.resolve() if args.record_rollout else None
    record_trial = None
    if record_path is not None:
        if record_path.suffix != ".npz" or record_path == output:
            raise ValueError("Record the rollout to a separate .npz file")
        if record_path.exists():
            raise FileExistsError(record_path)
        if not args.record_first_failure and not args.record_worst_tracking:
            record_trial = 0 if args.record_trial is None else args.record_trial
            if not 0 <= record_trial < num_envs:
                raise ValueError(f"Record trial must be between 0 and {num_envs - 1}")
    elif args.record_trial is not None or args.record_first_failure or args.record_worst_tracking:
        raise ValueError("Selecting a trial to record requires --record-rollout")

    env = make_env(training_files, rec_files, num_envs=num_envs, device=args.device, seed=args.seed,
                   mode="static" if args.case == "static" else "tracking", evaluation=True)
    with ExitStack() as resources:
        resources.callback(env.close)
        observations, _ = env.reset()
        if args.onnx_runtime is not None:
            from stablemimic.runtime import OnnxRuntimeActor

            actor = resources.enter_context(OnnxRuntimeActor(args.onnx, args.onnx_runtime))
            provenance = _runtime_provenance(actor, args.onnx)
        elif args.native_teacher:
            from stablemimic.native_teacher import NativeTeacher

            actor = NativeTeacher.from_checkpoint(env, args.native_teacher, config=args.teacher_config)
            provenance = {**actor.provenance, "weights": "native_supermimic_teacher",
                          "iteration": actor.provenance.get("iteration", actor.provenance.get("saved_step", 0))}
        elif args.causal_native:
            from stablemimic.causal_policy import build_policy

            actor, provenance = build_policy(env, observations, args)
        else:
            actor, provenance = _torch_benchmark_actor(args, observations)
        result = evaluate(env, actor, args.case, steps=args.steps, seed=args.seed, record_trial=record_trial,
                          sample_dance_phase=args.sample_dance_phase, record_first_failure=args.record_first_failure,
                          record_worst_tracking=args.record_worst_tracking, sample_tracking_phase=args.sample_tracking_phase)
        result["model"] = provenance
        result["physics_device"] = str(env.device)
        result["recovery_clips_loaded_for_reset"] = len(rec_files)
        if record_path is not None and "_recording" in result:
            import numpy as np

            recording = result.pop("_recording")
            record_trial = recording.pop("trial")
            weights_file = args.checkpoint or args.onnx or Path(provenance["checkpoint"])
            metadata = {
                "version": 1, "environment": "nominal mjlab Unitree G1", "case": args.case,
                "seed": args.seed, "batch_size": num_envs, "control_hz": result["control_hz"],
                "physics_dt_s": result["physics_dt_s"], "joint_names": recording.pop("joint_names"),
                "action_joint_names": list(POLICY_JOINTS),
                "action_step_convention": "Control issued at the recorded step, before advancing to the next state",
                "episode": result["episodes"][record_trial], "push": result.get("push"),
                "motion_manifest_sha256": hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest(),
                "model": {**provenance, "sha256": hashlib.sha256(weights_file.read_bytes()).hexdigest()},
            }
            record_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = record_path.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, metadata=json.dumps(metadata), **recording)
            temporary.replace(record_path)
            result["rollout_recording"] = {"path": str(record_path), "trial": record_trial,
                                           "samples": len(recording["steps"])}
        elif record_path is not None:
            status = "no_scored_tracking_frames" if args.record_worst_tracking else "no_matching_failure"
            result["rollout_recording"] = {"status": status}
        output.parent.mkdir(parents=True, exist_ok=True)
        _json(output, result)
        print(json.dumps({name: val for name, val in result.items() if name != "episodes"}, indent=2), flush=True)


def export(args):
    from stablemimic.policy import PELVIS_GRAVITY, TORSO_TRANSLATION, WAIST_ANGLES
    from stablemimic.task import ACTOR_FRAME, FPS, HISTORY

    obs = {"actor": torch.zeros(1, ACTOR_SIZE), "gate": torch.zeros(1, GATE_SIZE)}
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    fp = payload.get("fingerprint", {})
    arch = fp.get("architecture", "moe")
    tau = fp.get("gate_temperature", 1.0)
    actor = _actor(obs, "cpu", architecture=arch, gate_temperature=tau).eval()
    actor.load_state_dict(payload["actor_state_dict"])
    actor.obs_normalizer.eps = payload["normalizer_eps"]
    actor.freeze_normalizer = payload["normalizer_frozen"]
    if args.recovery_command_radius is not None:
        actor.set_recovery_command_radius(args.recovery_command_radius)
    if args.neutral_recovery_arms:
        actor.set_neutral_recovery_arms(True)
    deploy = DeploymentActor(actor).eval()
    generator = torch.Generator().manual_seed(0)
    feeds = (torch.randn(1, ACTOR_SIZE, generator=generator) * 0.2,
             torch.randn(1, GATE_SIZE, generator=generator) * 0.2)
    policy_frames = feeds[0].view(1, HISTORY, ACTOR_FRAME)
    policy_frames[..., -58:] = 0
    provenance = {
        "joint_names": list(POLICY_JOINTS), "control_hz": FPS, "history": HISTORY,
        "task": "mjlab G1 StableMimic", "iteration": payload["iteration"],
        "initialization": payload["initialization"], "architecture": arch,
    }
    if actor.recovery_command_radius is not None:
        radius = actor.recovery_command_radius
        provenance["recovery_command_radius_m"] = radius
        policy_frames[..., TORSO_TRANSLATION] = torch.tensor([2.0 * radius, 0.0, 0.1])
        policy_frames[..., PELVIS_GRAVITY] = torch.tensor([0.0, 0.0, -1.0])
        policy_frames[..., list(WAIST_ANGLES)] = 0
    if actor.neutral_recovery_arms:
        provenance["neutral_recovery_arms"] = True
        policy_frames[..., -1, PELVIS_GRAVITY] = torch.tensor([1.0, 0.0, 0.0])
    _export_graph(deploy, feeds, provenance, args.output)


def _export_graph(deploy, feeds, provenance, output):
    from tempfile import TemporaryDirectory

    import onnx
    from onnx.reference import ReferenceEvaluator
    from stablemimic.policy import deployment_metadata

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".stablemimic-export-", dir=output.parent) as directory:
        candidate = Path(directory) / output.name
        torch.onnx.export(deploy, feeds, str(candidate), input_names=["policy", "gate"],
                          output_names=["action", "gate_weights"], opset_version=17, dynamo=False)
        model = onnx.load(candidate)
        onnx.helper.set_model_props(model, {
            "stablemimic.mujoco.v1": json.dumps(deployment_metadata(), allow_nan=False),
            "stablemimic.mjlab.v1": json.dumps(provenance, allow_nan=False),
        })
        onnx.checker.check_model(model)
        with torch.no_grad():
            expected = deploy(*feeds)
        results = ReferenceEvaluator(model).run(None, {"policy": feeds[0].numpy(), "gate": feeds[1].numpy()})
        for value, target in zip(results, expected, strict=True):
            torch.testing.assert_close(torch.from_numpy(value), target, atol=2e-5, rtol=2e-5)
        onnx.save(model, candidate)
        output.hardlink_to(candidate)
    print(f"Verified ONNX action and routing parity in {output}")


def export_causal(args):
    from stablemimic.causal_policy import build_policy

    motions, _ = _paths(args.data.resolve(), "dance1_subject2", False, recovery_required=False)
    env = make_env(motions, [], num_envs=1, device="cpu", seed=463125, mode="tracking", evaluation=True)
    try:
        observations, _ = env.reset()
        policy, provenance = build_policy(env, observations, args)
        _export_graph(policy, (observations["actor"], observations["gate"]), provenance, args.output)
    finally:
        env.close()


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=LAFAN)
    prep.add_argument("--output", type=Path, default=DATA)
    prep.add_argument("--umr", type=Path, help="Trusted local UMR output NPZ for the dance comparison")
    prep.set_defaults(func=lambda a: print(json.dumps({key: len(val) if isinstance(val, list) else val
                                                       for key, val in prepare(a.source, a.output, a.umr).items()})))

    extension = commands.add_parser("prepare-locomotion")
    extension.add_argument("--base", type=Path, default=DATA)
    extension.add_argument("--source", type=Path, default=LAFAN)
    extension.add_argument("--output", type=Path, default=EXTENDED_DATA)
    extension.set_defaults(func=_prepare_locomotion)
    from stablemimic.physics_replay import add_arguments
    from stablemimic.model_experiment import add_fit_arguments, add_tracking_arguments
    from stablemimic.action_probe import add_arguments as add_probe_arguments
    from stablemimic.teacher_training import add_arguments as add_teacher_arguments, add_distill_arguments
    from stablemimic.latent_distill import add_arguments as add_encoder_arguments
    from stablemimic.parkour_training import add_arguments as add_parkour_arguments

    add_arguments(commands.add_parser("physics-replay"))
    add_fit_arguments(commands.add_parser("fit-dynamics"))
    add_tracking_arguments(commands.add_parser("train-imagined"))
    add_probe_arguments(commands.add_parser("audit-dynamics"))
    add_teacher_arguments(commands.add_parser("train-native-teacher"), EXTENDED_DATA)
    add_distill_arguments(commands.add_parser("distill-teacher"), EXTENDED_DATA)
    add_encoder_arguments(commands.add_parser("latent-distill"), EXTENDED_DATA)
    add_parkour_arguments(commands.add_parser("php-distill"), EXTENDED_DATA)

    training = commands.add_parser("train")
    evaluation = commands.add_parser("benchmark")
    for cmd in (training, evaluation):
        cmd.add_argument("--data", type=Path, default=DATA)
        cmd.add_argument("--motion", default="dance1_subject2",
                         help="Prepared name, all (eight dances), umr, or an expanded dataset split")
        cmd.add_argument("--raw-recovery", action="store_true")
        cmd.add_argument("--num-envs", type=int, default=100)
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--seed", type=int, default=20261118)
    training.set_defaults(func=train, num_envs=1024)
    training.add_argument("--run", type=Path, required=True)
    training.add_argument("--iterations", type=int, required=True)
    training.add_argument("--stop-at", help="Finish the current update and save at this ISO 8601 timestamp with timezone")
    training.add_argument("--mode", choices=("joint", "tracking", "recovery"), default="joint")
    training.add_argument("--variant", choices=("paper", "stable"), default="stable")
    training.add_argument("--architecture", choices=("moe", "single-mlp"), default="moe",
                          help="Actor 架构：双专家门控 MoE 或论文表 III/IV 的 Single-MLP 消融")
    training.add_argument("--gate-temperature", type=float, default=1.0,
                          help="门控 softmax 温度 tau（论文 Eq. 3）")
    training.add_argument("--entropy-coef", type=float, default=0.005,
                          help="作用于 29 维总熵的 PPO 熵系数（对齐 RSL-RL / BeyondMimic）")
    training.add_argument("--no-strict-tracking-termination", action="store_true",
                          help="关闭跟踪阶段的 BeyondMimic 轨迹偏离硬终止（仅保留跌倒终止）")
    training.add_argument("--std", type=float, default=0.55)
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument("--save-every", type=int, default=100)
    training.add_argument("--snapshot-every", type=int, default=0,
                          help="Keep numbered checkpoints at this interval (multiple of --save-every)")
    training.add_argument("--log-every", type=int, default=25)
    training.add_argument("--bf16", action="store_true")
    training.add_argument("--live-falls", action="store_true")
    training.add_argument("--push-curriculum", action="store_true",
                          help="Train with unannounced torso pushes at random headings and times")
    training.add_argument("--grounded-resets", action="store_true",
                          help="Correct floor penetration of randomized recovery resets after joint-limit clipping")
    training.add_argument("--reverse-curriculum", action="store_true",
                          help="Expand the starting states from near-standing to fallen as physical recoveries succeed")
    training.add_argument("--stationary-recovery-tail", action="store_true",
                          help="Use zero velocity when scoring the terminal get-up pose")
    training.add_argument("--mask-terminal-timeouts", action="store_true",
                          help="Skip timeout bootstrapping when the same step also terminates the episode")
    training.add_argument("--pelvis-assist", action="store_true",
                          help="Use progressively weaker pelvis assistance with unaided recovery probes during training")
    training.add_argument("--tune-recovery-only", action="store_true",
                          help="Keep the pretrained tracking expert and gate fixed while adapting the recovery expert")
    training.add_argument("--compile-rewards", action="store_true")
    training.add_argument("--tracking-episode-steps", type=int, default=72,
                          help="Maximum episode steps in a matched tracking run (50 Hz)")
    training.add_argument("--tracking-sample-fraction", type=float, default=0.70,
                          help="Fraction of each training clip available to matched tracking")
    training.add_argument("--matched-tracking", action="store_true",
                          help="Compare tracking experts under nominal physics and the shared six-term tracking reward")
    training.add_argument("--beyondmimic-tracking", action="store_true",
                          help="Use BeyondMimic's G1 terminations and adaptive start times in matched tracking")
    training.add_argument("--inherit-optimizer", action="store_true",
                          help="Carry over PPO optimizer moments and learning rate when initializing a local branch")
    initialization = training.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path)
    initialization.add_argument("--initialize-onnx", type=Path)
    initialization.add_argument("--initialize-checkpoint", type=Path,
                                help="Initialize actor and critic from a local checkpoint and start a fresh optimizer")

    evaluation.set_defaults(func=benchmark)
    evaluation.add_argument("--case", choices=("static", "push", "tracking"), required=True)
    evaluation.add_argument("--steps", type=int)
    evaluation.add_argument("--onnx-runtime", nargs="?", const=sys.executable, metavar="PYTHON",
                            help="Execute the ONNX graph with ONNX Runtime, optionally using another Python")
    evaluation.add_argument("--sample-dance-phase", action="store_true",
                            help="Stratify push trials across starting frames within each dance")
    evaluation.add_argument("--sample-tracking-phase", action="store_true",
                            help="Use a seeded interior window per motion for fixed-duration unforced tracking")
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--record-rollout", type=Path, help="Save one simulation rollout and reference as NPZ")
    selection = evaluation.add_mutually_exclusive_group()
    selection.add_argument("--record-trial", type=int, help="Zero-based environment to record (defaults to 0)")
    selection.add_argument("--record-first-failure", action="store_true",
                           help="Save the lowest-index failed trial from the exact evaluation that produced the scores")
    selection.add_argument("--record-worst-tracking", action="store_true",
                           help="Record the clip with the highest mean key-body position error, including when none fell")
    evaluation.add_argument("--recovery-command-radius", type=float,
                            help="Limit the recovery expert's horizontal torso command in meters")
    evaluation.add_argument("--neutral-recovery-arms", action="store_true",
                            help="Blend recovery arm commands toward nominal as pelvis tilt increases")
    weights = evaluation.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--onnx", type=Path)
    weights.add_argument("--native-teacher", type=Path, help="Evaluate a native SuperMimic teacher with its reference lookahead")
    weights.add_argument("--causal-native", type=Path, help="Run the native feedback decoder from deployment observations")

    causal_export = commands.add_parser("export-causal")
    causal_export.set_defaults(func=export_causal)
    causal_export.add_argument("--causal-native", type=Path, required=True)
    causal_export.add_argument("--data", type=Path, default=EXTENDED_DATA)
    causal_export.add_argument("--output", type=Path, required=True)
    causal_export.add_argument("--recovery-command-radius", type=float)
    causal_export.add_argument("--neutral-recovery-arms", action="store_true")
    for parser_with_native_actor in (evaluation, causal_export):
        parser_with_native_actor.add_argument("--teacher-config", type=Path,
                                             help="Original runner configuration for a stand-alone native actor")
        parser_with_native_actor.add_argument("--causal-encoder", type=Path,
                                             help="Use a distilled motion encoder from the same native teacher")
        parser_with_native_actor.add_argument("--recovery-checkpoint", type=Path,
                                             help="Use the recovery expert and proprioceptive gate from these weights")

    exporter = commands.add_parser("export")
    exporter.set_defaults(func=export)
    exporter.add_argument("--checkpoint", type=Path, required=True)
    exporter.add_argument("--output", type=Path, required=True)
    exporter.add_argument("--recovery-command-radius", type=float,
                          help="Embed a horizontal torso command limit for the recovery expert in meters")
    exporter.add_argument("--neutral-recovery-arms", action="store_true",
                          help="Embed tilt-dependent recovery arm commands in the exported graph")
    args = parser.parse_args()
    if hasattr(args, "num_envs") and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.command == "train" and (args.save_every < 1 or args.log_every < 1 or args.snapshot_every < 0
                                    or args.snapshot_every % args.save_every):
        parser.error("Use positive save/log intervals and a snapshot interval divisible by the save interval")
    args.func(args)
