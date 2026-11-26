"""Distill the native motion encoder without changing its feedback decoder."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_inv, quat_mul
from torch import nn
from torch.nn import functional as F

from stablemimic.causal_teacher import repeat_current_goal
from stablemimic.locomotion import motion_files
from stablemimic.model_experiment import DEFAULT_OFFICIAL
from stablemimic.motions import FPS
from stablemimic.native_teacher import JOINTS, NativeTeacher
from stablemimic.task import ACTION_CLIP, HISTORY, make_env


LATENT_DIM = 32
ROOT_PERTURBATION_DEG = (6.0, 6.0, 20.0)


class CausalMotionEncoder(nn.Module):
    """Encode four native-order joint command frames and current pelvis rotation."""

    def __init__(self, hidden_dims: tuple[int, ...] = (512, 256, 128)):
        super().__init__()
        self.hidden_dims = hidden_dims
        layers = []
        width = 2 * HISTORY * JOINTS + 6
        for size in hidden_dims:
            layers.extend((nn.Linear(width, size), nn.LayerNorm(size), nn.SiLU()))
            width = size
        self.encoder = nn.Sequential(*layers, nn.Linear(width, LATENT_DIM))

    def forward(self, q_history: torch.Tensor, dq_history: torch.Tensor,
                current_relative_root_rot6d: torch.Tensor) -> torch.Tensor:
        commands = torch.cat((q_history, dq_history / 5.0), dim=-1).flatten(-2)
        return self.encoder(torch.cat((commands, current_relative_root_rot6d), dim=-1)).tanh()


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_encoder(path: Path, teacher_sha256: str, device: torch.device | str) -> tuple[CausalMotionEncoder, dict]:
    """Reload the causal encoder only with the decoder it was trained against."""
    path = path.resolve(strict=True)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["format_version"] != 1:
        raise ValueError("Unsupported causal motion encoder version")
    provenance = saved["provenance"]
    if provenance["teacher"]["sha256"] != teacher_sha256:
        raise ValueError("The causal encoder was trained against another teacher checkpoint")
    with torch.random.fork_rng(devices=[]):
        encoder = CausalMotionEncoder(tuple(saved["hidden_dims"]))
    encoder.load_state_dict(saved["encoder"], strict=True)
    encoder.to(device).eval().requires_grad_(False)
    return encoder, {**provenance, "encoder_checkpoint": str(path), "encoder_sha256": _digest(path)}


class _MotionWindows:
    """Read train clips with a disjoint contiguous validation suffix per clip."""

    def __init__(self, paths: list[str], joint_names: list[str], num_goal_frames: int, stride: int,
                 validation_fraction: float, device: torch.device):
        states, lengths = [], []
        for path in paths:
            with np.load(path, allow_pickle=False) as motion:
                if motion["fps"].item() != FPS or motion["joint_names"].tolist() != joint_names:
                    raise ValueError(f"Teacher joint order or control frequency differs from {path}")
                ordered = ("root_pos_w", "root_quat_w", "joint_pos", "root_lin_vel_w", "root_ang_vel_w", "joint_vel")
                values = np.concatenate([motion[key] for key in ordered], axis=-1, dtype=np.float32)
            if not np.isfinite(values).all() or values.shape[1] != 13 + 2 * JOINTS:
                raise ValueError(f"Invalid motion state in {path}")
            states.append(torch.from_numpy(values))
            lengths.append(len(values))
        self.states = torch.cat(states).to(device)
        self.ends = torch.tensor(lengths, device=device).cumsum(0)
        self.starts = self.ends - torch.tensor(lengths, device=device)
        self.past = torch.arange(1 - HISTORY, 1, device=device)
        self.preview = torch.arange(num_goal_frames, device=device) * stride
        future = (num_goal_frames - 1) * stride
        train, validation, splits = [], [], []
        start = 0
        for path, length in zip(paths, lengths, strict=True):
            end = start + length
            split = end - max(1, int(length * validation_fraction))
            if split - future <= start or split + HISTORY - 1 >= end:
                raise ValueError(f"{path} is too short for the validation split and teacher preview")
            train.append(torch.arange(start, split - future, device=device))
            validation.append(torch.arange(split + HISTORY - 1, end, device=device))
            splits.append({"clip": Path(path).stem, "frames": length, "validation_start": split - start,
                           "train_anchors": split - future - start, "validation_anchors": end - split - HISTORY + 1})
            start = end
        self.train = torch.cat(train)
        self.validation = torch.cat(validation)
        self.splits = splits

    def windows(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        clip = torch.searchsorted(self.ends, frames, right=True)
        past = (frames[:, None] + self.past).maximum(self.starts[clip, None])
        preview = (frames[:, None] + self.preview).minimum(self.ends[clip, None] - 1)
        return self.states[past], self.states[preview]


def _decode(actor, latent: torch.Tensor, rep_state: torch.Tensor) -> torch.Tensor:
    # MultiEncoderAE places the tanh latent before normalized state history.
    return actor.decoder(torch.cat((latent, actor.obs_normalizer(rep_state[:, None]).flatten(1)), dim=-1))


@torch.no_grad()
def _batch(teacher, past: torch.Tensor, preview: torch.Tensor, generator: torch.Generator):
    from supermimic.utils.helpers import quat_to_rot6d

    root = preview[:, 0].clone()
    bounds = root.new_tensor(ROOT_PERTURBATION_DEG) * (math.pi / 180)
    angles = (2 * torch.rand((len(root), 3), device=root.device, generator=generator) - 1) * bounds
    root[:, 3:7] = quat_mul(root[:, 3:7], quat_from_euler_xyz(*angles.unbind(-1)))
    inverse = quat_inv(root[:, 3:7])[:, None].expand_as(preview[..., 3:7])
    rotations = quat_to_rot6d(quat_mul(inverse, preview[..., 3:7]))
    joints = torch.cat((preview[..., 7:7 + JOINTS], preview[..., -JOINTS:]), dim=-1)
    native_goal = torch.cat((joints.flatten(1), rotations.flatten(1)), dim=-1)
    actor = teacher.actor
    latent = actor.encoders["motion"](actor.goal_normalizers["motion"](native_goal)).tanh()
    rep = teacher.representation.represent(root)
    history = (past[..., 7:7 + JOINTS], past[..., -JOINTS:], rotations[:, 0])
    current_goal = torch.cat((joints[:, 0], rotations[:, 0]), dim=-1)
    return history, latent, rep, current_goal


def _joint_target(actions: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    return actions.clamp(-ACTION_CLIP, ACTION_CLIP) * scale + offset


def _loss(actor, prediction: torch.Tensor, target: torch.Tensor, rep: torch.Tensor,
          scale: torch.Tensor, offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        target_q = _joint_target(_decode(actor, target, rep), scale, offset)
    predicted_q = _joint_target(_decode(actor, prediction, rep), scale, offset)
    return F.mse_loss(prediction, target), F.mse_loss(predicted_q, target_q)


def train(args) -> dict:
    if min(args.updates, args.min_updates, args.batch_size, args.validate_every, args.validation_samples) < 1:
        raise ValueError("Updates, batch sizes, and validation interval must be positive")
    if not all(math.isfinite(value) for value in (args.learning_rate, args.joint_loss_weight, args.min_delta)):
        raise ValueError("Optimizer and validation settings must be finite")
    if (not 0 < args.validation_fraction < 0.5 or not 0 < args.learning_rate or args.joint_loss_weight < 0
            or args.min_updates > args.updates or args.patience < 0 or args.min_delta < 0):
        raise ValueError("Invalid validation fraction or optimizer settings")
    output = args.output.resolve()
    report_path = output.with_suffix(".json")
    if output.suffix != ".pt" or output.exists() or report_path.exists():
        raise ValueError("Use an unused .pt output path")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    paths = motion_files(args.data, "train")
    # Use the CPU scene only to verify the teacher and obtain PD metadata.
    env = make_env([paths[0]], [], num_envs=1, device="cpu", mode="tracking", seed=args.seed, evaluation=True)
    try:
        env.reset()
        teacher = NativeTeacher.from_checkpoint(env, args.teacher, config=args.teacher_config, official_src=args.official_src)
        drive = env.action_manager.get_term("joint_pos")
        scale = torch.as_tensor(drive.scale).reshape(-1, JOINTS)[0].clone()
        offset = torch.as_tensor(drive.offset).reshape(-1, JOINTS)[0].clone()
    finally:
        env.close()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    scale, offset = scale.to(device), offset.to(device)
    actor = teacher.actor.to(device)
    teacher.representation.to(device)
    dims = teacher.provenance
    if dims["goal_frames"] != 10 or actor.latent_dim != LATENT_DIM:
        raise ValueError("This encoder expects an official 10-frame, 32-latent motion teacher")
    windows = _MotionWindows(paths, dims["native_joint_names"], dims["goal_frames"], dims["goal_stride"],
                             args.validation_fraction, device)
    encoder = CausalMotionEncoder().to(device)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.learning_rate)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    valid_rng = torch.Generator(device=device).manual_seed(args.seed + 2)
    order = torch.randperm(len(windows.validation), device=device, generator=valid_rng)
    valid = windows.validation[order[:args.validation_samples]]

    def batch(frames, rng):
        return _batch(teacher, *windows.windows(frames), rng)

    @torch.no_grad()
    def validation():
        rng = torch.Generator(device=device).manual_seed(args.seed + 3)
        sums = torch.zeros(4, device=device)
        for frames in valid.split(args.batch_size):
            x, z, rep, current = batch(frames, rng)
            repeated_z = actor.encoders["motion"](actor.goal_normalizers["motion"](repeat_current_goal(current))).tanh()
            ours = _loss(actor, encoder(*x), z, rep, scale, offset)
            repeated = _loss(actor, repeated_z, z, rep, scale, offset)
            sums += len(frames) * torch.stack((*ours, *repeated))
        latent, joint, repeat_latent, repeat_joint = (sums / len(valid)).tolist()
        if not all(math.isfinite(value) for value in (latent, joint, repeat_latent, repeat_joint)):
            raise FloatingPointError("The causal encoder validation loss is nonfinite")
        return {"latent_mse": latent, "joint_target_rmse_rad": math.sqrt(joint),
                "repeat_latent_mse": repeat_latent, "repeat_joint_target_rmse_rad": math.sqrt(repeat_joint),
                "selection_loss": latent + args.joint_loss_weight * joint}

    history = [{"update": 0, **validation()}]
    print(json.dumps(history[-1]), flush=True)
    best_loss, best, best_update = float("inf"), None, None
    patience_loss, stale_validations = history[0]["selection_loss"], 0
    for update in range(1, args.updates + 1):
        choices = torch.randint(len(windows.train), (args.batch_size,), device=device, generator=generator)
        x, z, state, _ = batch(windows.train[choices], generator)
        latent, joint = _loss(actor, encoder(*x), z, state, scale, offset)
        loss = latent + args.joint_loss_weight * joint
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update % args.validate_every == 0 or update == args.updates:
            row = {"update": update, **validation()}
            history.append(row)
            print(json.dumps(row), flush=True)
            if row["selection_loss"] < best_loss:
                best_loss, best_update = row["selection_loss"], update
                best = {key: value.detach().to("cpu", copy=True) for key, value in encoder.state_dict().items()}
            if row["selection_loss"] < patience_loss - args.min_delta:
                patience_loss, stale_validations = row["selection_loss"], 0
            else:
                stale_validations += 1
            if args.patience and update >= args.min_updates and stale_validations >= args.patience:
                break
    if best is None:
        raise FloatingPointError("The causal encoder validation loss is nonfinite")
    provenance = {
        "teacher": dims,
        "training_manifest": str((args.data / "manifest.json").resolve()),
        "training_manifest_sha256": _digest(args.data / "manifest.json"),
        "training_clips": paths,
        "splits": windows.splits,
        "train_anchors": len(windows.train),
        "validation_anchors": len(windows.validation),
        "validation_anchors_scored": len(valid),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "joint_loss_weight": args.joint_loss_weight,
        "root_perturbation_deg": list(ROOT_PERTURBATION_DEG),
        "selected_update": best_update,
        "validation_fraction": args.validation_fraction,
        "optimizer_updates": update,
        "reference_anchors_processed": update * args.batch_size,
        "extra_physical_steps": 0,
        "stopping_rule": {"min_updates": args.min_updates, "max_updates": args.updates,
                          "validation_period": args.validate_every, "patience": args.patience, "min_delta": args.min_delta},
    }
    if device.type == "cuda":
        provenance["cuda_peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        provenance["cuda_peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        torch.save({"format_version": 1, "hidden_dims": encoder.hidden_dims,
                    "encoder": best, "provenance": provenance}, file)
    report = {**provenance, "validation": history, "encoder_checkpoint": str(output), "encoder_sha256": _digest(output)}
    with report_path.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    return report


def add_arguments(parser, data: Path) -> None:
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--teacher-config", type=Path)
    parser.add_argument("--official-src", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--min-updates", type=int, default=1)
    parser.add_argument("--patience", type=int, default=0,
                        help="Stop after this many validations without improvement, after --min-updates")
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--joint-loss-weight", type=float, default=4.0)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--validation-samples", type=int, default=2048)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.set_defaults(func=train)
