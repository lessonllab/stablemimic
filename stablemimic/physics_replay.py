"""Collect nominal mjlab tracking trajectories and matched open-loop action probes."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import torch
import warp as wp
import mujoco

from stablemimic.cli import _actor, _load_actor
from stablemimic.task import POLICY_JOINTS, make_env, reference


def _full_state(env, task):
    robot = task.robot.data
    return torch.cat((robot.root_link_pos_w - env.scene.env_origins, robot.root_link_quat_w,
                      robot.joint_pos, robot.root_link_lin_vel_w, robot.root_link_ang_vel_w,
                      robot.joint_vel), dim=-1)


def _target(task):
    state = task.tracking.states[task.track_frame]
    return torch.cat((state[:, :7], state[:, 13:42], state[:, 7:13], state[:, 42:]), dim=-1)


class FootContacts:
    """Two bit flags from detected foot–ground contacts at the final physics substep."""

    def __init__(self, env):
        self.env = env
        model = env.sim.mj_model
        self.foot = torch.zeros(model.ngeom, device=env.device, dtype=torch.long)
        self.ground = torch.tensor(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE, device=env.device)
        if not self.ground.any():
            raise ValueError("The nominal tracking probes require a plane floor")
        for i in range(model.ngeom):
            name = (model.geom(i).name or "").split("/")[-1]
            for side, bit in (("left", 1), ("right", 2)):
                if name.startswith(f"{side}_foot") and name.endswith("_collision"):
                    self.foot[i] = bit
        if not all((self.foot == bit).any().item() for bit in (1, 2)):
            raise ValueError("Missing G1 foot collision geometries")

    def read(self):
        data = self.env.sim.wp_data
        contacts = data.contact
        count = wp.to_torch(data.nacon)
        geom = wp.to_torch(contacts.geom).long()
        valid = (torch.arange(len(geom), device=geom.device) < count[0]) & (wp.to_torch(contacts.dist) <= 0)
        a, b = geom.clamp(0, len(self.foot) - 1).unbind(-1)
        bits = (self.foot[a] * self.ground[b] + self.foot[b] * self.ground[a]) * valid
        world = wp.to_torch(contacts.worldid).long().clamp(0, self.env.num_envs - 1)
        flags = bits.new_zeros(self.env.num_envs, 2)
        flags.scatter_add_(0, world[:, None].expand(-1, 2), torch.stack((bits == 1, bits == 2), -1).long())
        return ((flags[:, 0] > 0).long() + 2 * (flags[:, 1] > 0)).to(torch.uint8)


def _offsets(lengths, ids, generator, steps, probe):
    # Fit and directional-validation windows use disjoint time ranges of the training clips.
    lower = (lengths * (0.80 if probe else 0)).long()
    upper = (lengths * (1.00 if probe else 0.70)).long() - steps - 1
    if (upper <= lower).any():
        raise ValueError("Clips are too short for the requested disjoint segments")
    fraction = torch.rand(len(ids), generator=generator)
    return lower[ids] + (fraction * (upper[ids] - lower[ids])).long()


def _balanced_clips(paths, count, generator):
    if count % 4:
        raise ValueError("Balanced collection needs a multiple of four trajectories")
    ids = []
    for name, seats in (("dance", count // 2), ("walk", count // 4), ("run", count // 4)):
        pool = torch.tensor([i for i, p in enumerate(paths) if p.stem.startswith(name)])
        if not len(pool):
            raise ValueError(f"No training motions for {name}")
        shuffled = pool[torch.randperm(len(pool), generator=generator)]
        ids.append(shuffled.repeat((seats + len(pool) - 1) // len(pool))[:seats])
    return torch.cat(ids)[torch.randperm(count, generator=generator)]


@torch.inference_mode()
def collect(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.replicas, args.rounds, args.steps) < 1 or args.warmup < 0 or args.noise < 0 or args.epsilon <= 0:
        raise ValueError("Invalid rollout counts, exploration or probe amplitude")
    paths = [p.resolve(strict=True) for p in args.motion]
    if any(p.stem.split("_")[0] in ("run2", "walk4") for p in paths):
        raise ValueError("Fit and calibrate on the training families; run2 and walk4 are reserved for final evaluation")
    probe = args.mode == "probe"
    proposed = None
    if args.directions:
        if not probe:
            raise ValueError("Directional suggestions can be replayed only in a probe")
        proposed = torch.load(args.directions, map_location="cpu", weights_only=True)
    branches = 4 if probe else 1
    size = len(paths) * args.replicas
    generator = torch.Generator().manual_seed(args.seed)
    start = time.monotonic()
    env = make_env(list(map(str, paths)), [], num_envs=size * branches, device=args.device, seed=args.seed,
                   mode="tracking", evaluation=True)
    try:
        # Each environment is an independent world. Put replicas at the same local origin for paired comparisons.
        env.scene.env_origins.zero_()
        task = reference(env)
        obs, _ = env.reset()
        actor = _actor(obs, env.device).eval()
        _load_actor(actor, args.checkpoint)
        contacts = FootContacts(env)
        clip = torch.arange(size) % len(paths)
        length = (task.tracking.ends - task.tracking.starts).cpu()
        records = []
        for round_index in range(args.rounds):
            if args.group_balanced:
                clip = _balanced_clips(paths, size, generator)
                task.eval_clip_ids = clip.repeat(branches).to(env.device)
            initial = _offsets(length, clip, generator, args.warmup + args.steps, probe)
            task.eval_start_offsets = initial.repeat(branches).to(env.device)
            obs, _ = env.reset()
            for _warmup in range(args.warmup):
                base = actor.routing(obs)[0][:size]
                obs, _, _, _, _ = env.step(base.repeat(branches, 1))
            states = [_full_state(env, task)]
            targets = [_target(task)]
            aligned_xy = [(task.xy - env.scene.env_origins[:, :2]).clone()]
            alignment_events = [task.alignment_events.clone()]
            feet = [contacts.read()]
            actions = []
            direction = torch.randn(size, 29, generator=generator).to(env.device)
            if proposed is not None:
                rows = slice(round_index * size, (round_index + 1) * size)
                if (proposed["directions"].shape != (args.rounds * size, 29)
                        or not torch.equal(proposed["clip"][rows], clip)
                        or not torch.equal(proposed["offset"][rows], initial + args.warmup)):
                    raise ValueError("The supplied directions and physical probe starts do not match")
                direction = proposed["directions"][rows].to(env.device)
                if not torch.isfinite(direction).all() or (direction.norm(dim=-1) == 0).any():
                    raise ValueError("Nonfinite or zero proposed action direction")
            direction = direction / direction.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
            for step in range(args.steps):
                base = actor.routing(obs)[0][:size]
                if probe:
                    perturb = args.epsilon * direction if step == 0 else torch.zeros_like(direction)
                    action = torch.cat((base, base, base + perturb, base - perturb))
                else:
                    action = base + torch.randn(size, 29, generator=generator).to(env.device) * args.noise
                obs, _, term, trunc, _ = env.step(action)
                if (term | trunc).any():
                    raise RuntimeError("Unexpected reset in open-loop physics collection")
                states.append(_full_state(env, task))
                targets.append(_target(task))
                aligned_xy.append((task.xy - env.scene.env_origins[:, :2]).clone())
                alignment_events.append(task.alignment_events.clone())
                feet.append(contacts.read())
                actions.append(action)
            target = torch.stack(targets, dim=1)
            target[..., :2] += aligned_xy[0][:, None, :] if probe else torch.stack(aligned_xy, dim=1)
            result = {"states": torch.stack(states, dim=1), "actions": torch.stack(actions, dim=1),
                      "targets": target, "contacts": torch.stack(feet, dim=1),
                      "alignment_events": torch.stack(alignment_events, dim=1)}
            # Keep each four-way probe adjacent in the saved data, with branch as axis 1.
            result = {key: val.reshape(branches, size, *val.shape[1:]).transpose(0, 1).cpu().contiguous()
                      for key, val in result.items()}
            if not probe:
                result = {key: val[:, 0] for key, val in result.items()}
            result.update(clip=clip, offset=initial + args.warmup)
            records.append(result)
        payload = {key: torch.cat([r[key] for r in records]) for key in records[0]}
        if not all(torch.isfinite(payload[k]).all() for k in ("states", "targets", "actions")):
            raise FloatingPointError("Nonfinite physical trajectories")
        payload["metadata"] = {
            "mode": args.mode, "clips": [p.stem for p in paths], "source_sha256": [
                hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
            "physical_steps": args.rounds * size * branches * (args.steps + args.warmup),
            "elapsed_s": time.monotonic() - start, "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), "seed": args.seed,
            "action_joints": list(POLICY_JOINTS), "state_joints": list(task.robot.joint_names), "dt": env.step_dt,
            "exploration_std": 0 if probe else args.noise, "eps_rms": args.epsilon if probe else None,
            "direction_sha256": hashlib.sha256(args.directions.read_bytes()).hexdigest() if args.directions else None,
            "branches": ["nominal", "nominal_repeat", "positive", "negative"] if probe else ["collect"],
            "reset_sampling": "dance:walk:run=2:1:1" if args.group_balanced else "uniform_per_clip",
            "context": "fixed nominal mjlab G1", "contact_bits": {"left": 1, "right": 2},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(args.output)
        print(f"{args.mode}: {payload['states'].shape} at {args.output}, "
              f"{payload['metadata']['physical_steps']} physical steps", flush=True)
    finally:
        env.close()


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("mode", choices=("fit", "probe"))
    parser.add_argument("--motion", nargs="+", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=463125)
    parser.add_argument("--replicas", type=int, default=16, help="Independent starting states per clip and round")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--noise", type=float, default=0.20)
    parser.add_argument("--epsilon", type=float, default=0.12)
    parser.add_argument("--group-balanced", action="store_true")
    parser.add_argument("--directions", type=Path, help="Replay model-suggested first actions on matching probe starts")
    parser.set_defaults(func=collect)
