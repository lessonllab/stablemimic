"""Fit and reload the official SuperMimic dynamics on local physical tracking replay."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import torch

from stablemimic.task import make_env


DEFAULT_OFFICIAL = Path("/home/ljc/superamp/experiments/loopmimic_paper/official/src")
REPLAY_MOTION = Path(__file__).resolve().parents[1] / "motion_data_npz/stablemimic_v1/tracking/dance1_subject2.npz"


def official_source(source):
    source = source.resolve(strict=True)
    files = ("models.py", "representations.py", "sim_context.py", "learners/wm_learner.py",
             "learners/policy_learner.py", "learners/learner_utils.py", "utils/gencoord_helpers.py")
    package = source / "supermimic"
    digests = {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in files}
    sys.path.insert(0, str(source))
    for name in ("models", "representations", "learners.wm_learner", "learners.policy_learner", "sim_context"):
        module = importlib.import_module(f"supermimic.{name}")
        if not Path(module.__file__).resolve().is_relative_to(package):
            raise RuntimeError("A different SuperMimic checkout was already imported in this process")
    return {"src": str(source), "sha256": digests}


def nominal_env(device):
    return make_env([str(REPLAY_MOTION)], [], num_envs=1, seed=128, device=device, mode="tracking", evaluation=True)


def upright(state):
    return (state[..., 2] >= 0.50) & ((1 - 2 * state[..., 4:6].square().sum(-1)) >= 0.50)


def fit(args):
    from stablemimic.cli import _json
    from stablemimic.supermimic_dynamics import GenCoordDynamics

    if min(args.updates, args.batch_size, args.width, args.horizon, args.log_every) < 1:
        raise ValueError("Model sizes, horizon, updates and log interval must be positive")
    if args.run.exists():
        raise FileExistsError(args.run)
    start = time.monotonic()
    official = official_source(args.official_src)
    payload = torch.load(args.replay, map_location="cpu", weights_only=True)
    metadata = payload["metadata"]
    if metadata["mode"] != "fit":
        raise ValueError("Only physical training trajectories may be used to fit the model")
    env = nominal_env(args.device)
    try:
        env.reset()
        torch.manual_seed(args.seed)
        model = GenCoordDynamics.from_env(env, horizon=args.horizon, batch_size=args.batch_size, num_batches=1,
                                          hidden_dims=(args.width,) * 3, learning_rate=args.learning_rate)
        if (tuple(metadata["state_joints"]) != model.joint_names or metadata["dt"] != env.step_dt
                or tuple(metadata["action_joints"]) != model._layout()["policy_joints"]):
            raise ValueError("Replay and environment have incompatible joints or control rates")
        states, actions = (payload[key].to(args.device) for key in ("states", "actions"))
        active = upright(states)
        mask = active[:, :-1] & active[:, 1:]
        args.run.mkdir(parents=True)
        _json(args.run / "config.json", {"official": official, "options": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
            "collection": metadata, "eligible_physical_transitions": int(mask.sum()),
            "recorded_transitions": actions.shape[0] * actions.shape[1]})
        context = states.new_empty((len(states), 0))
        with (args.run / "metrics.jsonl").open("x", buffering=1) as log:
            for i in range(0, args.updates, args.log_every):
                n = min(args.log_every, args.updates - i)
                stats = model.fit(states, actions, context, updates=n, seed=args.seed + i,
                                  valid_steps=mask, update_normalization=(i == 0))
                if not all(torch.isfinite(torch.tensor(v)).item() for v in stats.values()):
                    raise FloatingPointError("The official world-model learner returned a nonfinite loss")
                record = {"updates": i + n, "physical_steps": metadata["physical_steps"],
                          "elapsed_s": metadata["elapsed_s"] + time.monotonic() - start,
                          "wm_training_steps": (i + n) * args.batch_size * args.horizon, **stats}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                print(f"World model {i+n}/{args.updates}  loss {stats['Loss/state']:.4f}", flush=True)
                tmp = args.run / "latest.pt.tmp"
                model.save(tmp)
                tmp.replace(args.run / "latest.pt")
    finally:
        env.close()


def add_fit_arguments(parser):
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--official-src", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=55371)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--log-every", type=int, default=100)
    parser.set_defaults(func=fit)


def train_tracking_expert(args):
    from stablemimic.cli import _actor, _json, _load_actor
    from stablemimic.supermimic_dynamics import GenCoordDynamics
    from stablemimic.supermimic_tracking import TrackingBPTT

    if args.run.exists() or min(args.updates, args.save_every, args.horizon, args.batch_size) < 1:
        raise ValueError("Choose a new run directory and positive training parameters")
    start = time.monotonic()
    official = official_source(args.official_src)
    wm_config = json.loads((args.dynamics.parent / "config.json").read_text())
    if official["sha256"] != wm_config["official"]["sha256"]:
        raise ValueError("Policy optimization and model fitting must use the same official code")
    training = torch.load(args.replay, weights_only=True, map_location="cpu")
    meta = training["metadata"]
    initial_digest = hashlib.sha256(args.initialize_checkpoint.read_bytes()).hexdigest()
    if (meta["mode"] != "fit" or initial_digest != meta["checkpoint_sha256"]
            or meta != wm_config["collection"]):
        raise ValueError("Use the model and physical replay collected from the requested starting policy")
    modeling = json.loads((args.dynamics.parent / "metrics.jsonl").read_text().splitlines()[-1])
    env = nominal_env(args.device)
    try:
        obs, _ = env.reset()
        actor = _actor(obs, args.device)
        original = _load_actor(actor, args.initialize_checkpoint)
        wm = GenCoordDynamics.from_checkpoint(env, args.dynamics)
        trainer = TrackingBPTT.from_env(env, wm, actor, horizon=args.horizon, batch_size=args.batch_size,
                                        learning_rate=args.learning_rate)
        frozen = {k: v.clone() for k, v in actor.state_dict().items() if not k.startswith("mlp.experts.0.")}
        states, actions, targets = (training[key].to(args.device) for key in ("states", "actions", "targets"))
        active = upright(states)
        mask = active[:, :-1] & active[:, 1:]
        context = states.new_empty((len(states), 0))
        if "alignment_events" in training:
            events = training["alignment_events"].to(args.device)
            mask &= events[:, :-1] == events[:, 1:]
        parent_cost = original.get("tracking_cost", {})
        physical = meta["physical_steps"] + parent_cost.get("physical_steps", 0)
        seed_cost = parent_cost.get("elapsed_s", 0) + modeling["elapsed_s"]
        imagined_prior = parent_cost.get("imagined_steps", 0)
        init = {"checkpoint": str(args.initialize_checkpoint.resolve()), "sha256": initial_digest,
                "iteration": original["iteration"], "parent_initialization": original["initialization"]}
        options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}
        args.run.mkdir(parents=True)
        _json(args.run / "config.json", {"options": options, "official": official, "initialization": init,
                                         "collection": meta, "wm_accounting": modeling,
                                         "dynamics_sha256": hashlib.sha256(args.dynamics.read_bytes()).hexdigest()})
        with (args.run / "metrics.jsonl").open("x", buffering=1) as log:
            for i in range(0, args.updates, args.save_every):
                n = min(args.save_every, args.updates - i)
                stats = trainer.update(states, actions, targets, context, updates=n, seed=args.seed + i, valid_steps=mask)
                if not all(torch.isfinite(torch.as_tensor(v)).item() for v in stats.values()):
                    raise FloatingPointError("Nonfinite model-based policy update")
                actual = actor.state_dict()
                if any(not torch.equal(actual[key], value) for key, value in frozen.items()):
                    raise RuntimeError("A frozen gate, recovery expert or normalization tensor changed")
                if not all(p.isfinite().all().item() for p in actor.mlp.experts[0].parameters()):
                    raise FloatingPointError("Nonfinite tracking expert")
                iteration = i + n
                cost = {"physical_steps": physical, "elapsed_s": seed_cost + time.monotonic() - start,
                        "imagined_steps": imagined_prior + iteration * args.horizon * args.batch_size}
                record = {"iteration": iteration, **stats, "batch_imagined_steps": stats["imagined_steps"], **cost}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                tmp = args.run / "latest.pt.tmp"
                torch.save({"actor_state_dict": actual, "critic_state_dict": original["critic_state_dict"],
                            "iteration": iteration, "initialization": init, "normalizer_frozen": actor.freeze_normalizer,
                            "normalizer_eps": actor.obs_normalizer.eps, "tracking_cost": cost,
                            "method": "official_supermimic_bptt_stablemimic_expert",
                            "optimizers": [o.state_dict() for o in trainer.learner.actor_optimizers]}, tmp)
                tmp.replace(args.run / "latest.pt")
                (args.run / f"model_{iteration}.pt").hardlink_to(args.run / "latest.pt")
                print(json.dumps(record), flush=True)
    finally:
        env.close()


def add_tracking_arguments(parser):
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dynamics", type=Path, required=True)
    parser.add_argument("--initialize-checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--official-src", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=463125)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.00002)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=25)
    parser.set_defaults(func=train_tracking_expert)
