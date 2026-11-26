"""Run the pinned SuperMimic tracking teacher on the local training split."""

from __future__ import annotations

from dataclasses import asdict
import json
from collections import deque
import hashlib
import os
from pathlib import Path
import time
from unittest.mock import patch

import torch

from stablemimic.locomotion import motion_files
from stablemimic.model_experiment import DEFAULT_OFFICIAL, official_source


def train(args):
    from stablemimic.cli import _json

    if args.run.exists() or min(args.num_envs, args.iterations, args.snapshot_every, args.batch_size) < 1:
        raise ValueError("Choose a new run directory and positive training settings")
    official = official_source(args.official_src)
    os.environ["WANDB_MODE"] = "disabled"
    import supermimic.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg
    from supermimic.runners import supermimic_runner as runner_module
    from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
    from supermimic.scripts.train_utils import create_env, setup_device

    # The native runner also calls W&B's remote artifact-pruning API in disabled mode.
    # All snapshots of this local experiment live in the run directory.
    runner_module.log_model_artifact = lambda *args, **kwargs: None

    start = time.monotonic()
    run = args.run.resolve()
    task_name = "SuperMimic-GenCoord-G1"
    files = motion_files(args.data, "train")
    if args.actor_fixed_root_height is not None and not args.causal_current:
        raise ValueError("A fixed actor height is supported for current-goal tracking")
    if args.pelvis_feedback and (not args.causal_current or args.actor_fixed_root_height is None):
        raise ValueError("Pelvis feedback requires --causal-current and --actor-fixed-root-height")
    actor_cfg = {"goal": "current_repeated" if args.causal_current else "native_lookahead",
                 "fixed_root_height": args.actor_fixed_root_height}
    if args.pelvis_feedback:
        actor_cfg["pelvis_feedback"] = True
    initial = None
    source_has_feedback = False
    if args.warm_native_run:
        source = args.warm_native_run.resolve(strict=True)
        source_cfg = json.loads((source / "config.json").read_text())
        if source_cfg["motion_files"] != files or source_cfg["task_id"] != task_name:
            raise ValueError("Warm start requires a native teacher trained on the same training clips")
        total = source_cfg["runner_cfg"]["max_iterations"]
        source_inputs = source_cfg.get("actor_inputs", {})
        source_has_feedback = source_inputs.get("pelvis_feedback", False)
        if source_has_feedback and not args.pelvis_feedback:
            raise ValueError("Include --pelvis-feedback when warm-starting this feedback actor")
        if (args.pelvis_feedback and source_inputs.get("goal") == "current_repeated"
                and source_inputs.get("fixed_root_height") != args.actor_fixed_root_height):
            raise ValueError("Use the warm causal actor's fixed-height setting to preserve its initial behavior")
        sources = {"actor": source / f"teacher_{total}.pt",
                   "world_model": source / "world_model.pt", "critic": source / "critic.pt"}
        initial = {"source": str(source), "source_actor_iteration": total, "source_config": source_cfg["initialization"],
                   "source_physical_steps": total * source_cfg["num_envs"],
                   "initial_files": {k: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                                     for k, p in sources.items()},
                   "world_model_and_critic": "latest upstream periodic snapshots", "optimizer": "fresh"}
    env_cfg = load_env_cfg(task_name, play=False)
    env_cfg.seed = args.seed
    env_cfg.commands["motion"].motion_file = files
    env_cfg.commands["motion"].sampling_mode = "external"
    cfg = SuperMimicRunnerCfg(run_name=run.name, max_iterations=args.iterations, buffer_size=args.buffer_size,
                              save_interval=args.snapshot_every, log_interval=100,
                              dynamics_hidden_dims=(args.width,) * 3)
    cfg.policy.batch_size = args.batch_size
    cfg.wm.batch_size = args.batch_size
    cfg.wm.num_batches = 4
    run.mkdir(parents=True)
    _json(run / "config.json", {"official": official, "task_id": task_name, "motion_files": files,
                                "seed": args.seed, "num_envs": args.num_envs, "initialization": initial,
                                "actor_inputs": actor_cfg,
                                "runner_cfg": asdict(cfg)})
    device = setup_device(args.device)
    env = create_env(env_cfg, args.num_envs, device)

    class LocalRunner(SuperMimicRunner):
        collected_ticks = 0

        def _create_log_dir(self, *parts):
            return run

        def _init_policy(self):
            original_builder = runner_module.build_actor

            def build_actor(cfg, world, device):
                actor = original_builder(cfg, world, device)
                if initial is not None:
                    saved_actor = torch.load(sources["actor"], weights_only=True, map_location=device)["actor"]
                    if not source_has_feedback:
                        actor.load_state_dict(saved_actor, strict=True)
                if args.causal_current:
                    from stablemimic.causal_training import constrain_causal_motion_actor

                    constrain_causal_motion_actor(actor, hide_root_height=args.actor_fixed_root_height is not None,
                                                  root_height=args.actor_fixed_root_height or 0.0)
                if args.pelvis_feedback:
                    from stablemimic.pelvis_feedback import install_pelvis_feedback

                    install_pelvis_feedback(actor, world.representation)
                if source_has_feedback:
                    actor.load_state_dict(saved_actor, strict=True)
                return actor

            # The upstream learner initializes its optimizer and captures the
            # actor parameters during this call. Build the complete actor first.
            with patch.object(runner_module, "build_actor", build_actor):
                super()._init_policy()
            if initial is not None:
                self._wm.load_bundle(torch.load(sources["world_model"], weights_only=True, map_location=self.device))
                self.policy_learner.critic.load_state_dict(torch.load(sources["critic"], weights_only=True,
                                                                      map_location=self.device))

        def save_actor_snapshot(self):
            n = self.collected_ticks
            state = {"task_id": task_name, "runner_cfg": asdict(cfg), "actor": self.policy_learner.actor.state_dict(),
                     "physical_steps": n * env.num_envs, "elapsed_s": time.monotonic() - start,
                     "initialization": initial, "iteration": n, "actor_inputs": actor_cfg}
            temp = run / "actor_snapshot.tmp"
            torch.save(state, temp)
            temp.replace(run / f"teacher_{n}.pt")
            with (run / "snapshots.jsonl").open("a") as out:
                out.write(json.dumps({k: state[k] for k in ("iteration", "physical_steps", "elapsed_s")}) + "\n")

        def step(self):
            if self.collected_ticks and self.collected_ticks % args.snapshot_every == 0:
                self.save_actor_snapshot()
            result = super().step()
            self.collected_ticks += 1
            return result

    try:
        runner = LocalRunner(env=env, cfg=cfg, task_id=task_name, registry_name=None, device=device)
        runner.run()
        runner.save_actor_snapshot()
    finally:
        env.close()


def add_arguments(parser, data):
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--official-src", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=463125)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=12000)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--buffer-size", type=int, default=256)
    parser.add_argument("--snapshot-every", type=int, default=1000)
    parser.add_argument("--causal-current", action="store_true", help="Use only the current goal in the actor")
    parser.add_argument("--actor-fixed-root-height", type=float, help="Remove root-height sensing from that actor")
    parser.add_argument("--pelvis-feedback", action="store_true",
                        help="Feed measured current pelvis-relative XYZ to a zero-initialized actor residual")
    parser.add_argument("--warm-native-run", type=Path, help="Use a completed native run's actor, dynamics and critic")
    parser.set_defaults(func=train)


def distill(args):
    from stablemimic.cli import _actor, _json, _load_actor, _paths
    from stablemimic.locomotion import training_group_index
    from stablemimic.native_teacher import NativeTeacher
    from stablemimic.task import make_env
    from stablemimic.teacher_distill import TrackingDAgger

    if min(args.num_envs, args.rounds, args.steps, args.updates, args.batch_size, args.replay_rounds, args.snapshot_every) < 1:
        raise ValueError("Use positive simulation and optimization budgets")
    if args.run.exists():
        raise FileExistsError(args.run)
    start = time.monotonic()
    tracking, recovery = _paths(args.data, "train", False)
    env = make_env(tracking, recovery, num_envs=args.num_envs, mode="tracking", device=args.device, seed=args.seed,
                   variant="paper", matched_tracking=True, sampling_groups=tuple(training_group_index(args.data)),
                   tracking_episode_steps=args.episode_steps, tracking_sample_fraction=args.motion_fraction)
    try:
        obs, _ = env.reset()
        student = _actor(obs, args.device)
        parent = _load_actor(student, args.initialize_checkpoint)
        teacher = NativeTeacher.from_checkpoint(env, args.teacher, config=args.teacher_config)
        learner = TrackingDAgger(env, student, teacher, minimum_tracking_weight=args.minimum_gate)
        optim = torch.optim.Adam(learner.tracking_parameters, lr=args.learning_rate)
        frozen = {k: v.clone() for k, v in student.state_dict().items() if not k.startswith("mlp.experts.0.")}
        init = {"checkpoint": str(args.initialize_checkpoint.resolve()), "iteration": parent["iteration"],
                "sha256": hashlib.sha256(args.initialize_checkpoint.read_bytes()).hexdigest(),
                "parent_initialization": parent["initialization"], "teacher": teacher.provenance}
        args.run.mkdir(parents=True)
        options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}
        _json(args.run / "config.json", {"options": options, "initialization": init,
                                         "training_motions": tracking, "teacher": teacher.provenance})
        replay = deque(maxlen=args.replay_rounds)
        previous_cost = parent.get("student_training_cost", {})
        gen = torch.Generator(device=args.device).manual_seed(args.seed + 234)
        with (args.run / "metrics.jsonl").open("x", buffering=1) as log:
            for iteration in range(1, args.rounds + 1):
                anneal_end = args.anneal_end or args.rounds
                beta = max(0., 1. - max(0, iteration - 2) / max(1, anneal_end - 2))
                rows, metrics = learner.collect(steps=args.steps, teacher_probability=beta, seed=args.seed + iteration,
                                                teacher_block=args.teacher_block)
                usable = rows.select("actor", "gate", "teacher_joint_target", "valid")[rows["valid"]]
                if not len(usable):
                    raise ValueError("Physical collection returned no valid teacher labels")
                replay.append(usable)
                data = torch.cat(list(replay))
                loss_sum = torch.zeros((), device=args.device)
                for _ in range(args.updates):
                    ids = torch.randint(len(data), (args.batch_size,), device=args.device, generator=gen)
                    loss = learner.loss(data[ids], ankle_weight=args.ankle_weight)
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(learner.tracking_parameters, 1.0, error_if_nonfinite=True)
                    optim.step()
                    loss_sum += loss.detach()
                state = student.state_dict()
                if any(not torch.equal(state[key], value) for key, value in frozen.items()):
                    raise RuntimeError("Distillation changed a frozen gate, recovery expert or normalization tensor")
                physical = iteration * args.num_envs * args.steps
                cost = {"physical_steps": previous_cost.get("physical_steps", 0) + physical,
                        "elapsed_s": previous_cost.get("elapsed_s", 0.0) + time.monotonic() - start,
                        "imagined_steps": 0}
                record = {**metrics, "iteration": iteration, "teacher_probability": beta, **cost,
                          "valid_rows": len(usable), "replay_rows": len(data),
                          "phase_physical_steps": physical,
                          "supervised_updates": iteration * args.updates,
                          "mean_joint_target_loss": float(loss_sum / args.updates)}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                tmp = args.run / "latest.pt.tmp"
                torch.save({"actor_state_dict": state, "critic_state_dict": parent["critic_state_dict"],
                            "iteration": iteration, "initialization": init, "normalizer_frozen": True,
                            "normalizer_eps": student.obs_normalizer.eps, "student_training_cost": cost,
                            "method": "supermimic_teacher_dagger_stablemimic_expert",
                            "optimizer": optim.state_dict()}, tmp)
                tmp.replace(args.run / "latest.pt")
                if iteration % args.snapshot_every == 0 or iteration == args.rounds:
                    (args.run / f"model_{iteration}.pt").hardlink_to(args.run / "latest.pt")
                print(json.dumps(record), flush=True)
    finally:
        env.close()


def add_distill_arguments(parser, data):
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--teacher-config", type=Path)
    parser.add_argument("--initialize-checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=463125)
    parser.add_argument("--num-envs", type=int, default=336)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=72)
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--minimum-gate", type=float, default=0.80)
    parser.add_argument("--replay-rounds", type=int, default=4)
    parser.add_argument("--episode-steps", type=int, default=72)
    parser.add_argument("--motion-fraction", type=float, default=0.70)
    parser.add_argument("--anneal-end", type=int, help="Collection round at which teacher control reaches zero")
    parser.add_argument("--teacher-block", action="store_true", help="Select teacher or student control for a collection block")
    parser.add_argument("--snapshot-every", type=int, default=1)
    parser.add_argument("--ankle-weight", type=float, default=1.0)
    parser.set_defaults(func=distill)
