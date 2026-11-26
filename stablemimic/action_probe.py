"""Compare differentiable action directions with paired real simulator rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import StatisticsError, correlation, fmean, median

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics

from stablemimic.supermimic_dynamics import JOINTS, STATE_DIM, STATE_LAYOUT, GenCoordDynamics
from stablemimic.task import POLICY_JOINTS, PPO_DISCOUNT, _kernel, reference


HORIZONS = (1, 4, 8)
DIRECTION_HORIZON = 4
BRANCHES = ("nominal", "nominal_repeat", "positive", "negative")
STATE_WIDTHS = tuple(width for _, width in STATE_LAYOUT)
JOINT_POSITION = slice(7, 7 + JOINTS)


def motion_to_gencoord(states: torch.Tensor) -> torch.Tensor:
    """Convert raw MotionBank states into the GenCoord native-joint layout."""
    pose, twist, joints, joint_velocity = states.split((7, 6, JOINTS, JOINTS), dim=-1)
    return torch.cat((pose, joints, twist, joint_velocity), dim=-1)


def tracking_fk(env) -> ForwardKinematics:
    """Build the differentiable FK for the same tracked bodies as the real task."""
    env = env.unwrapped
    task = reference(env)
    indexing = task.robot.indexing
    if task.cfg.body_names[0] != "pelvis":
        raise ValueError("The tracking kernel requires the pelvis as its first body")
    return ForwardKinematics(env.sim.mj_model, indexing.body_ids, indexing.joint_q_adr, task.body_rows,
                             dtype=task.robot.data.joint_pos.dtype, device=env.device)


def tracking_kernel(fk: ForwardKinematics, states: torch.Tensor, targets: torch.Tensor, *,
                    root_offset: torch.Tensor | None = None) -> torch.Tensor:
    """Return unscaled six-term kernel scores for matching GenCoord frames.

    Inputs have shape [B,...,71], in native joint order and the same coordinate
    frame. Use root_offset for a translation still to be applied to the reference
    root. It may be [B,3] or broadcastable to [B,...,3]. A reference that already
    includes the displacement uses the default zero offset.
    """
    if states.ndim < 2 or states.shape != targets.shape or states.shape[-1] != STATE_DIM:
        raise ValueError("Tracking kernel requires matching states and targets shaped [B,...,71]")
    leading = states.shape[:-1]
    flat = states.reshape(-1, STATE_DIM)
    actual = fk(*flat.split(STATE_WIDTHS, dim=-1))
    goal = fk(*targets.reshape(-1, STATE_DIM).split(STATE_WIDTHS, dim=-1))
    if root_offset is None:
        offset = flat.new_zeros((len(flat), 3))
    else:
        offset = root_offset.to(flat)
        if states.ndim > 2 and offset.shape == (len(states), 3):
            offset = offset.reshape(len(states), *((1,) * (states.ndim - 2)), 3)
        offset = offset.expand(*leading, 3).reshape(-1, 3)
    recovery = torch.zeros(len(flat), dtype=torch.bool, device=flat.device)
    return _kernel(*actual, *goal, offset, recovery, differentiable=True).reshape(leading)


def _equal_rows(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left == right).reshape(len(left), -1).all(dim=1)


def _validate(payload: dict, fk: ForwardKinematics, dynamics: GenCoordDynamics):
    states, actions, targets, contacts = (payload[k] for k in ("states", "actions", "targets", "contacts"))
    meta = payload["metadata"]
    if meta.get("mode") != "probe" or tuple(meta.get("branches", ())) != BRANCHES:
        raise ValueError(f"Expected the probe branch order {BRANCHES}")
    if tuple(meta["action_joints"]) != POLICY_JOINTS:
        raise ValueError("Probe actions must follow StableMimic policy joint order")
    if tuple(meta["state_joints"]) != tuple(fk.joint_names) or tuple(meta["state_joints"]) != dynamics.joint_names:
        raise ValueError("Probe states, forward kinematics and model must share native joint order")
    if dynamics.context_dim != 0:
        raise ValueError("Fixed nominal physics probes require zero model context columns")
    if not math.isclose(meta["dt"], dynamics.env.step_dt, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Probe and model control timesteps differ")
    if actions.ndim != 4 or actions.shape[1] != len(BRANCHES) or actions.shape[-1] != JOINTS:
        raise ValueError("Expected probe actions shaped [N,4,T,29]")
    count, _, steps, _ = actions.shape
    if not count or steps < max(HORIZONS):
        raise ValueError("Expected a nonempty batch of probes with at least eight transitions")
    if states.shape != (count, len(BRANCHES), steps + 1, STATE_DIM) or targets.shape != states.shape:
        raise ValueError("Expected matched probe states and targets shaped [N,4,T+1,71]")
    if contacts.shape != states.shape[:-1] or contacts.dtype != torch.uint8 or (contacts > 3).any():
        raise ValueError("Expected unsigned two-bit contact masks shaped [N,4,T+1]")
    clip, offset = payload["clip"], payload["offset"]
    for indices, low, high in ((clip, 0, len(meta["clips"])), (offset, 0, None)):
        if (indices.shape != (count,) or indices.dtype != torch.long or (indices < low).any()
                or (high is not None and (indices >= high).any())):
            raise ValueError("Invalid probe clip indices or initial clip frames")
    if not all(x.is_floating_point() for x in (states, actions, targets)):
        raise ValueError("Probe state, target and action tensors must be floating-point")

    first = actions[:, :, 0]
    midpoint = (first[:, 2] + first[:, 3]) / 2
    half_delta = (first[:, 2] - first[:, 3]) / 2
    epsilon = half_delta.square().mean(-1).sqrt()
    rounding = 8 * torch.finfo(actions.dtype).eps * first[:, 0].abs().clamp_min(1.0)
    expected_epsilon = float(meta["eps_rms"])
    if not math.isfinite(expected_epsilon) or expected_epsilon <= 0:
        raise ValueError("Probe eps_rms must be finite and positive")
    checks = {
        "initial_state_mismatch": _equal_rows(states[:, :, 0], states[:, :1, 0]),
        "nominal_repeat_actions_mismatch": _equal_rows(actions[:, 0], actions[:, 1]),
        "future_actions_mismatch": _equal_rows(actions[:, :, 1:], actions[:, :1, 1:]),
        "reference_frames_mismatch": _equal_rows(targets, targets[:, :1]),
        "asymmetric_first_action": ((midpoint - first[:, 0]).abs() <= rounding).all(-1),
        "perturbation_rms_mismatch": torch.isclose(epsilon, epsilon.new_tensor(expected_epsilon), atol=1e-7, rtol=1e-5),
        "nonfinite_input": torch.stack([torch.isfinite(x).reshape(count, -1).all(1)
                                         for x in (states, targets, actions)]).all(0),
        "zero_quaternion": torch.stack([(x[..., 3:7].square().sum(-1) > 0).reshape(count, -1).all(1)
                                         for x in (states, targets)]).all(0),
    }
    valid = torch.stack(list(checks.values())).all(0)
    failures = {k: (~v).nonzero().flatten().tolist() for k, v in checks.items()}
    return valid.nonzero().flatten(), failures, half_delta, epsilon


def _motion_family(clip: str) -> str:
    clip = Path(clip).stem.lower()
    return next((family for family in ("dance", "walk", "run") if clip.startswith(family)), "other")


def _contact_transition(bits: list[int]) -> str:
    transitions = list(zip(bits, bits[1:]))
    if any(after & ~before for before, after in transitions):
        return "touchdown"
    return "liftoff_only" if any(before != after for before, after in transitions) else "unchanged"


def _pearson(rows: list[dict], model_key: str) -> float | None:
    try:
        return correlation([row[model_key] for row in rows], [row["physics_central_difference"] for row in rows])
    except StatisticsError:
        return None


def _summarize(rows: list[dict]) -> dict:
    selected = [row for row in rows if row["identifiable"]]
    return {
        "probes": len(rows), "identifiable": len(selected),
        "sign_agreement": fmean(row["model_sign"] == row["physics_sign"] for row in selected) if selected else None,
        "pearson_identifiable": _pearson(selected, "model_directional_derivative"),
        "pearson_all_valid": _pearson(rows, "model_directional_derivative"),
        "model_centered_pearson_identifiable": _pearson(selected, "model_central_difference"),
        "median_physics_repeat_noise": median(row["physics_repeat_noise"] for row in rows) if rows else None,
        "max_physics_repeat_noise": max((row["physics_repeat_noise"] for row in rows), default=None),
        "mean_predicted_root_error_m": fmean(x for row in rows for x in row["predicted_root_error_m"]) if rows else None,
        "mean_predicted_joint_mae_rad": fmean(x for row in rows for x in row["predicted_joint_mae_rad"]) if rows else None,
    }


def _nominal_gradients(dynamics, fk, states, actions, targets, discount):
    initial = states[:, 0, 0].to(dynamics.device).clone()
    nominal = actions[:, 0, :max(HORIZONS)].to(dynamics.device).clone().detach().requires_grad_(True)
    target = targets[:, 0, 1:max(HORIZONS) + 1].to(dynamics.device).clone()
    roll = dynamics.predict(initial, nominal, initial.new_empty((len(initial), 0)))
    weight = roll.new_tensor(discount).pow(torch.arange(DIRECTION_HORIZON, device=roll.device))
    score = (tracking_kernel(fk, roll[:, :DIRECTION_HORIZON], target[:, :DIRECTION_HORIZON]) * weight).sum() / weight.sum()
    return torch.autograd.grad(score, nominal)[0][:, 0]


@torch.inference_mode(False)
@torch.enable_grad()
def audit_action_directions(dynamics: GenCoordDynamics, fk: ForwardKinematics, payload: dict, *,
                            batch_size: int = 32, discount: float = PPO_DISCOUNT,
                            noise_multiple: float = 2.0, score_floor: float = 1e-6,
                            emit_directions: bool = False) -> dict:
    """Score an 8-transition direction probe with one action VJP per horizon and batch."""
    if batch_size < 1 or not 0 < discount <= 1 or not math.isfinite(noise_multiple) or noise_multiple < 0:
        raise ValueError("Invalid probe batching, discount or noise multiple")
    if not math.isfinite(score_floor) or score_floor < 0:
        raise ValueError("The score floor must be finite and nonnegative")
    valid, failures, half_delta, epsilon = _validate(payload, fk, dynamics)
    states, actions, targets, contacts = (payload[k] for k in ("states", "actions", "targets", "contacts"))
    meta = payload["metadata"]
    first_gradients = actions.new_empty((len(actions), JOINTS), device="cpu") if emit_directions else None
    records = []
    for i, (clip_id, offset) in enumerate(zip(payload["clip"].tolist(), payload["offset"].tolist(), strict=True)):
        clip = meta["clips"][clip_id]
        records.append({"probe": i, "clip": clip, "start_frame_in_clip": offset, "motion_family": _motion_family(clip),
                        "contacts": contacts[i, :, :max(HORIZONS) + 1].tolist(), "horizons": {}})
    for name, indices in failures.items():
        for i in indices:
            records[i].setdefault("invalid", []).append(name)

    steps = max(HORIZONS)
    for indices in valid.split(batch_size):
        source_ids = indices.tolist()
        count = len(source_ids)
        if not count:
            continue
        real = states[indices, :, 1:steps + 1].to(dynamics.device).clone()
        goal = targets[indices, :, 1:steps + 1].to(dynamics.device).clone()
        initial = states[indices, 0, 0].to(dynamics.device).clone()
        controls = actions[indices, :, :steps].to(dynamics.device).clone()
        context = initial.new_empty((count, 0))
        magnitude = epsilon[indices].to(dynamics.device)
        direction = half_delta[indices].to(dynamics.device) / magnitude[:, None]
        nominal_action = controls[:, 0].detach().requires_grad_(True)
        nominal = dynamics.predict(initial, nominal_action, context)
        with torch.no_grad():
            alternatives = dynamics.predict(initial.repeat_interleave(2, dim=0), controls[:, 2:].flatten(0, 1),
                                            context.repeat_interleave(2, dim=0)).reshape_as(real[:, 2:])
            predicted = torch.cat((nominal.detach()[:, None].expand_as(real[:, :2]), alternatives), dim=1)
            real_scores = tracking_kernel(fk, real, goal)
            model_scores = tracking_kernel(fk, predicted, goal)
        kernel = tracking_kernel(fk, nominal, goal[:, 0])
        if not all(torch.isfinite(x).all().item() for x in (predicted, real_scores, model_scores, kernel)):
            raise FloatingPointError(f"Nonfinite prediction or tracking score for probes {source_ids}")

        discounts = nominal.new_tensor(discount).pow(torch.arange(steps, device=nominal.device))
        for horizon in HORIZONS:
            weight = discounts[:horizon] / discounts[:horizon].sum()
            objective = (kernel[:, :horizon] * weight).sum()
            grad, = torch.autograd.grad(objective, nominal_action, retain_graph=horizon < steps)
            if first_gradients is not None and horizon == DIRECTION_HORIZON:
                first_gradients[indices.cpu()] = grad[:, 0].cpu()
            slope = (grad[:, 0] * direction).sum(-1)
            if not torch.isfinite(slope).all().item():
                raise FloatingPointError(f"Nonfinite action derivatives for probes {source_ids} at horizon {horizon}")
            measured = (real_scores[..., :horizon] * weight).sum(-1)
            estimated = (model_scores[..., :horizon] * weight).sum(-1)
            signal = (measured[:, 2] - measured[:, 3]) / 2
            noise = (measured[:, 0] - measured[:, 1]).abs() / 2
            identifiable = signal.abs() > (noise_multiple * noise).clamp_min(score_floor)
            difference = predicted[:, :, horizon - 1] - real[:, :, horizon - 1]
            row_fields = {
                "physics_scores": measured.tolist(), "model_scores": estimated.tolist(),
                "model_directional_derivative": slope.tolist(), "physics_central_difference": (signal / magnitude).tolist(),
                "model_central_difference": ((estimated[:, 2] - estimated[:, 3]) / (2 * magnitude)).tolist(),
                "physics_half_score_difference": signal.tolist(), "repeat_half_score_noise": noise.tolist(),
                "physics_repeat_noise": (noise / magnitude).tolist(), "identifiable": identifiable.tolist(),
                "model_sign": slope.sign().int().tolist(), "physics_sign": signal.sign().int().tolist(),
                "predicted_root_error_m": difference[..., :3].norm(dim=-1).tolist(),
                "predicted_joint_mae_rad": difference[..., JOINT_POSITION].abs().mean(-1).tolist(),
            }
            for j, index in enumerate(source_ids):
                record = records[index]
                bits = record["contacts"]
                record["epsilon_action_rms"] = float(magnitude[j])
                record["horizons"][str(horizon)] = {
                    **{key: values[j] for key, values in row_fields.items()},
                    "nominal_contact_transition": _contact_transition(bits[0][:horizon + 1]),
                    "perturbed_contact_disagreement": bits[2][:horizon + 1] != bits[3][:horizon + 1],
                }

    summaries = {}
    for horizon in map(str, HORIZONS):
        scored = [p for p in records if horizon in p["horizons"]]
        by_motion = {}
        by_contact = {}
        by_both = {}
        for p in scored:
            row = p["horizons"][horizon]
            family, contact = p["motion_family"], row["nominal_contact_transition"]
            by_motion.setdefault(family, []).append(row)
            by_contact.setdefault(contact, []).append(row)
            by_both.setdefault(family, {}).setdefault(contact, []).append(row)
        summaries[horizon] = {
            "all": _summarize([p["horizons"][horizon] for p in scored]),
            "by_motion_family": {k: _summarize(v) for k, v in by_motion.items()},
            "by_nominal_contact_transition": {k: _summarize(v) for k, v in by_contact.items()},
            "by_motion_and_contact": {k: {c: _summarize(v) for c, v in group.items()} for k, group in by_both.items()},
        }
    report = {
        "source_metadata": meta, "probes_total": len(records), "probes_valid": len(valid), "invalid_probe_ids": failures,
        "definitions": {
            "timing": "Predict eight successive states from all eight control actions; score predicted and real s[t+1] against target[t+1].",
            "coordinates": "Recorded states and targets share the environment-local origin and world axes. The stored reference already includes initial XY alignment.",
            "score": "Normalized discounted mean of the unscaled six-term tracking kernel over successors 1 through H.",
            "perturbation": "Epsilon is the RMS of (positive minus negative) / 2 on the first action in policy order.",
            "model_directional_derivative": "Differentiate the nominal score with respect to action 0 and project along the unit-RMS perturbation.",
            "physics_central_difference": "(positive score minus negative score) / (2 * epsilon).",
            "physics_repeat_noise": "abs(nominal score minus repeat score) / (2 * epsilon), using the same score scale.",
            "identifiable": "The absolute physical half-score difference exceeds both the score floor and the noise multiple times its repeat half-score noise.",
            "prediction_errors": "Endpoint root Euclidean error and mean absolute native-joint angle error; branch order matches the source.",
            "contact_transition": "On the nominal branch, touchdown means any new foot contact, liftoff_only means a change without a new contact, unchanged means neither.",
        },
        "discount": discount, "noise_multiple": noise_multiple, "score_floor": score_floor,
        "horizons": summaries, "probes": records,
    }
    if first_gradients is not None:
        # If the true pair cannot be scored, its nominal episode still supplies a direction.
        missing = torch.tensor([p["probe"] for p in records if "invalid" in p], dtype=torch.long, device=states.device)
        for indices in missing.split(batch_size):
            if len(indices):
                result = _nominal_gradients(dynamics, fk, states[indices], actions[indices], targets[indices], discount)
                first_gradients[indices.cpu()] = result.cpu()
        if not torch.isfinite(first_gradients).all().item():
            raise FloatingPointError("Nonfinite nominal first-action gradients")
        rms = first_gradients.square().mean(-1).sqrt()
        unit = first_gradients / torch.where(rms > 0, rms, 1.0)[:, None]
        report["emitted_directions"] = {
            "directions": unit, "gradient_rms": rms,
            "clip": payload["clip"].cpu().clone(), "offset": payload["offset"].cpu().clone(),
            "metadata": {
                "horizon": DIRECTION_HORIZON, "discount": discount, "steps": max(HORIZONS),
                "clips": meta["clips"], "action_joints": meta["action_joints"], "state_joints": meta["state_joints"],
                "dt": meta["dt"],
                "definition": "Normalized discounted tracking ascent gradient of nominal action 0, scaled to unit RMS. Zero gradients give zero directions. Rows preserve archive order.",
            },
        }
    return report


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from stablemimic.model_experiment import DEFAULT_OFFICIAL, REPLAY_MOTION

    parser.add_argument("--probe", type=Path, required=True, help="Four-branch physical probe archive")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Fitted GenCoord dynamics")
    parser.add_argument("--official-src", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--motion", type=Path, default=REPLAY_MOTION, help="Prepared motion used to instantiate the nominal G1 task")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--emit-directions", type=Path, help="Save nominal 4-step ascent directions in archive order")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.set_defaults(func=run)


def run(args) -> None:
    from stablemimic.model_experiment import official_source
    from stablemimic.task import make_env

    if args.emit_directions is not None and args.output.resolve() == args.emit_directions.resolve():
        raise ValueError("The report and direction archive require separate output paths")
    outputs = [args.output] if args.emit_directions is None else [args.output, args.emit_directions]
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
    official = official_source(args.official_src)
    payload = torch.load(args.probe, map_location="cpu", weights_only=True)
    env = make_env([str(args.motion.resolve(strict=True))], [], num_envs=1, device=args.device,
                   seed=payload["metadata"]["seed"], mode="tracking", evaluation=True)
    try:
        env.reset()
        dynamics = GenCoordDynamics.from_checkpoint(env, args.checkpoint)
        result = audit_action_directions(dynamics, tracking_fk(env), payload, batch_size=args.batch_size,
                                         emit_directions=args.emit_directions is not None)
    finally:
        env.close()
    result["official"] = official
    for name in ("probe", "checkpoint"):
        file = getattr(args, name)
        result[name] = {"path": str(file.resolve()), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    if args.emit_directions is not None:
        directions = result.pop("emitted_directions")
        directions["metadata"].update(calibration_sha256=result["probe"]["sha256"],
                                      model_sha256=result["checkpoint"]["sha256"],
                                      calibration=result["probe"]["path"], model=result["checkpoint"]["path"])
        args.emit_directions.parent.mkdir(parents=True, exist_ok=True)
        with args.emit_directions.open("xb") as stream:
            torch.save(directions, stream)
        result["directions"] = str(args.emit_directions.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())
