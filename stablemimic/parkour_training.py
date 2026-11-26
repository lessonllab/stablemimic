"""Train the paper tracking expert on its own trajectories using PHP's student objective."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from math import log
from pathlib import Path
import signal
import time

import torch
from rsl_rl.algorithms import PPO

from stablemimic.cli import _config, _json, _load_actor, _paths
from stablemimic.locomotion import training_group_index
from stablemimic.native_teacher import NativeTeacher
from stablemimic.task import make_env
from stablemimic.vec_env import StableMimicVecEnvWrapper


def _canonical_fingerprint(values: dict) -> dict:
    from stablemimic.parkour_distill import ParkourDistillConfig

    current = dict(values)
    if "distillation" in current:
        current["distillation"] = asdict(ParkourDistillConfig(**current["distillation"]))
    return current


def train(args):
    from stablemimic.parkour_distill import ParkourDistillConfig

    size = args.num_envs * args.steps
    if (min(args.iterations, args.steps, args.num_envs, args.minibatches, args.epochs, args.snapshot_every) < 1
            or size % args.minibatches or not 0 < args.std or args.learning_rate <= 0):
        raise ValueError("Use positive settings and a rollout divisible by the number of minibatches")
    if args.run.exists():
        raise FileExistsError(args.run)
    start = time.monotonic()
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    previous_handlers = {}
    env = None
    try:
        for stop_signal in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[stop_signal] = signal.signal(stop_signal, request_stop)
        motions, recovery = _paths(args.data, "train", False)
        env = make_env(motions, recovery, num_envs=args.num_envs, mode="tracking", device=args.device,
                       variant="paper", seed=args.seed, matched_tracking=True,
                       sampling_groups=tuple(training_group_index(args.data)), tracking_episode_steps=1000,
                       tracking_sample_fraction=1.0)
        wrapper = StableMimicVecEnvWrapper(env, mask_terminal_timeouts=True)
        obs = wrapper.get_observations()
        cfg = _config(args)
        cfg["num_steps_per_env"] = args.steps
        cfg["algorithm"].update(class_name="stablemimic.parkour_distill:ParkourDistillPPO",
                                num_learning_epochs=args.epochs, num_mini_batches=args.minibatches,
                                entropy_coef=0.001, desired_kl=0.01, gamma=0.99, lam=0.95)
        learner = PPO.construct_algorithm(obs, wrapper, cfg, args.device)
        teacher = NativeTeacher.from_checkpoint(env, args.teacher)
        initial = args.resume or args.initialize_checkpoint
        parent = _load_actor(learner.actor, initial)
        learner.critic.load_state_dict(parent["critic_state_dict"])
        options = ParkourDistillConfig(ppo_start_epoch=0, dagger_end_epoch=args.dagger_end,
                                       pure_distillation=args.pure_distillation, parkour_rollout=args.parkour_rollout)
        learner.attach_teacher(wrapper, teacher, options=options)
        fingerprint = {
            "teacher_sha256": teacher.provenance["sha256"],
            "motion_manifest_sha256": hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest(),
            "distillation": asdict(options), "num_envs": args.num_envs, "num_steps_per_env": args.steps,
            "learning_epochs": args.epochs, "minibatches": args.minibatches, "seed": args.seed,
            "initial_std": args.std, "learning_rate": args.learning_rate, "bfloat16": args.bf16,
        }
        previous_steps = 0
        previous_elapsed = 0.
        iteration = 0
        if args.resume:
            previous = _canonical_fingerprint(parent.get("php_fingerprint", {}))
            if previous != fingerprint:
                raise ValueError("Use the same teacher, student method, sampling and optimization settings to resume")
            learner.load(parent, None, strict=True)
            iteration = parent["iteration"]
            previous_steps = parent["student_training_cost"]["physical_steps"]
            previous_elapsed = parent["student_training_cost"]["elapsed_s"]
            init = parent["initialization"]
        else:
            dist = learner.actor.distribution
            with torch.no_grad():
                if dist.std_type == "log":
                    dist.log_std_param.fill_(log(args.std))
                else:
                    dist.std_param.fill_(args.std)
            init = {"checkpoint": str(initial.resolve()), "iteration": parent["iteration"],
                    "sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
                    "parent_initialization": parent.get("initialization"), "teacher": teacher.provenance}
        if iteration >= args.iterations:
            raise ValueError("Requested iterations must exceed the input training iteration")
        args.run.mkdir(parents=True)
        _json(args.run / "config.json", {"options": {k: str(v) if isinstance(v, Path) else v for k, v in
                                                      vars(args).items() if k != "func"},
                                         "fingerprint": fingerprint, "initialization": init,
                                         "training_clips": motions, "teacher": teacher.provenance})
        initial_iteration = iteration
        frozen = {k: v.clone() for k, v in learner.actor.state_dict().items()
                  if k.startswith(("mlp.experts.1.", "mlp.gate.", "obs_normalizer."))}

        def training_cost():
            return {"physical_steps": previous_steps + (iteration - initial_iteration) * size,
                    "imagined_steps": 0, "elapsed_s": previous_elapsed + time.monotonic() - start}

        def save_snapshot(cost):
            weights = learner.actor.state_dict()
            if any(not torch.equal(weights[k], v) for k, v in frozen.items()):
                raise RuntimeError("A frozen actor component changed during tracking distillation")
            state = learner.save()
            state.update(iteration=iteration, initialization=init, student_training_cost=cost,
                         normalizer_eps=learner.actor.obs_normalizer.eps, normalizer_frozen=True,
                         method="php_student_dagger_ppo", php_fingerprint=fingerprint)
            temp = args.run / "latest.pt.tmp"
            torch.save(state, temp)
            temp.replace(args.run / "latest.pt")
            (args.run / f"model_{iteration}.pt").hardlink_to(args.run / "latest.pt")

        saved_iteration = None
        with (args.run / "metrics.jsonl").open("x", buffering=1) as metrics:
            while iteration < args.iterations and not stop_requested:
                learner.begin_round(iteration)
                reward_sum = torch.zeros((), device=args.device)
                done_sum = torch.zeros_like(reward_sum)
                with torch.inference_mode():
                    for _ in range(args.steps):
                        obs, reward, done, _ = learner.collect_step(obs)
                        reward_sum += reward.mean()
                        done_sum += done.float().mean()
                    learner.compute_returns(obs)
                detail = learner.update()
                iteration += 1
                cost = training_cost()
                row = {**detail, **cost, "iteration": iteration, "student_control_fraction": 1.,
                       "sim_reward": float(reward_sum / args.steps), "done_rate": float(done_sum / args.steps)}
                metrics.write(json.dumps(row, allow_nan=False) + "\n")
                if iteration == 1 or iteration % 10 == 0:
                    print(json.dumps(row), flush=True)
                if iteration % args.snapshot_every == 0 or iteration == args.iterations:
                    save_snapshot(cost)
                    saved_iteration = iteration
        if stop_requested:
            if saved_iteration != iteration:
                save_snapshot(training_cost())
            print(f"Stopped at completed round {iteration}", flush=True)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            for stop_signal, handler in previous_handlers.items():
                signal.signal(stop_signal, handler)


def add_arguments(parser, data):
    parser.set_defaults(func=train)
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--teacher", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--initialize-checkpoint", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=463127)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatches", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--std", type=float, default=0.01)
    parser.add_argument("--dagger-end", type=int, default=10000)
    parser.add_argument("--snapshot-every", type=int, default=100)
    parser.add_argument("--pure-distillation", action="store_true")
    parser.add_argument("--parkour-rollout", action="store_true",
                        help="Use the PHP termination curriculum, true timeout bootstrap and scheduled exploration std")
    parser.add_argument("--bf16", action="store_true")
