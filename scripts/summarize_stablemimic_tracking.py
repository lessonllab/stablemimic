"""Compare saved PPO and SuperMimic tracking evaluations at measured training budgets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


TRACKING_ERRORS = ("mpbpe_mm", "mjae_rad", "mjave_rad_s", "rel_acc_mm_per_frame2")


def read_run(path: Path, rollout_steps: int | None) -> tuple[dict, dict[int, tuple[int, float, int | None]]]:
    config = json.loads((path / "config.json").read_text())
    options = config.get("options", config)
    num_envs = options.get("num_envs")
    if rollout_steps is None:
        rollout_steps = options.get("num_steps_per_env", config.get("num_steps_per_env"))
        if rollout_steps is None and options.get("command") == "train" and "source_sha256" in config:
            # Legacy StableMimic configurations use the mjlab G1 PPO runner's 24-step rollout.
            rollout_steps = 24
    logged = {}
    elapsed = 0.0
    sampled_steps = 0
    last_imagined_steps = 0
    start_iteration = None
    previous_iteration = None
    step_sources, time_sources = set(), set()
    with (path / "metrics.jsonl").open() as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break  # The training process may be writing its final line.
                raise
            iteration = row["iteration"]
            if start_iteration is None:
                start_iteration = iteration
            if previous_iteration is not None and iteration <= previous_iteration:
                raise ValueError(f"Metric iterations must increase in {path} at {iteration}")
            gap = previous_iteration is not None and iteration > previous_iteration + 1
            step_source = "physical_steps" if "physical_steps" in row else "env_steps"
            cumulative = row.get(step_source)
            if cumulative is None:
                if gap:
                    raise ValueError(f"Sparse metrics in {path} require cumulative physical_steps or env_steps")
                if not (isinstance(num_envs, int) and num_envs > 0 and isinstance(rollout_steps, int)
                        and rollout_steps > 0):
                    raise ValueError(f"Specify rollout steps for {path}, or supply cumulative env_steps in its metrics")
                cumulative = sampled_steps + num_envs * rollout_steps
                step_source = "num_envs * rollout_steps_per_env"
            if not isinstance(cumulative, int) or cumulative < sampled_steps:
                raise ValueError(f"Invalid cumulative physical steps in {path} at {iteration}")
            imagined = row.get("imagined_steps")
            if imagined is not None:
                if not isinstance(imagined, int) or imagined < last_imagined_steps:
                    raise ValueError(f"Invalid cumulative imagined_steps in {path} at {iteration}")
                last_imagined_steps = imagined
            time_source = "elapsed_s"
            next_elapsed = row.get(time_source)
            if next_elapsed is None:
                if gap:
                    raise ValueError(f"Sparse metrics in {path} require cumulative elapsed_s")
                next_elapsed = elapsed + row["seconds"]
                time_source = "sum of update seconds"
            if not math.isfinite(next_elapsed) or next_elapsed < elapsed:
                raise ValueError(f"Invalid cumulative training duration in {path} at {iteration}")
            sampled_steps = cumulative
            elapsed = next_elapsed
            step_sources.add(step_source)
            time_sources.add(time_source)
            logged[iteration] = (sampled_steps, elapsed, imagined)
            previous_iteration = iteration
    if not logged:
        raise ValueError(f"No complete training metric rows in {path}")
    return {
        "run": str(path.resolve()), "start_iteration": start_iteration, "num_envs": num_envs,
        "rollout_steps_per_env": rollout_steps, "resume": options.get("resume"),
        "initialization": config.get("initialization"), "physical_step_sources": sorted(step_sources),
        "training_clock_sources": sorted(time_sources),
    }, logged


def _finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _window_protocol(data: dict, clips: list[dict], path: Path) -> dict:
    window = data["tracking_window"]
    steps, hz, horizon = (data.get(key) for key in ("steps", "control_hz", "horizon_s"))
    warmup_seconds = data.get("tracking_init_excluded_s")
    if (not isinstance(window, dict) or type(steps) is not int or steps < 1
            or window.get("steps") != steps or type(data.get("seed")) is not int or window.get("seed") != data["seed"]
            or not _finite_number(hz) or hz <= 0 or not _finite_number(horizon)
            or not math.isclose(horizon, steps / hz, rel_tol=0, abs_tol=1e-6)
            or not _finite_number(warmup_seconds) or warmup_seconds < 0
            or data.get("resets_during_rollout") != 0):
        raise ValueError(f"Inconsistent fixed-window duration, seed or resets in {path}")
    warmup = round(warmup_seconds * hz)
    scored, acceleration_scored = steps - warmup, steps - warmup - 2
    if not math.isclose(warmup_seconds * hz, warmup, rel_tol=0, abs_tol=1e-6) or acceleration_scored < 1:
        raise ValueError(f"Fixed window in {path} must include scored steps after warmup")

    offsets = window.get("offsets")
    trial_ids = [row.get("trial") for row in clips]
    if (not isinstance(offsets, list) or len(offsets) != len(clips)
            or any(type(offset) is not int or offset < 0 for offset in offsets)
            or any(type(trial_id) is not int for trial_id in trial_ids)
            or set(trial_ids) != set(range(len(clips)))):
        raise ValueError(f"Expected one sampled phase per trial in {path}")
    for row in clips:
        start, stop = row.get("initial_command_frame"), row.get("final_command_frame")
        trajectory = row.get("tracking_trajectory", {})
        errors = row.get("tracking_errors", {})
        if (type(start) is not int or type(stop) is not int
                or start < offsets[row["trial"]] or stop - start != steps
                or not isinstance(trajectory, dict) or trajectory.get("frames") != steps + 1
                or row.get("tracking_frames_scored") != scored
                or row.get("acceleration_frames_scored") != acceleration_scored
                or not isinstance(errors, dict) or any(not _finite_number(errors.get(key)) for key in TRACKING_ERRORS)):
            raise ValueError(f"Incomplete fixed window for {row['clip']} in {path}")
    trajectory = data.get("tracking_trajectory", {})
    if (data.get("tracking_frames_scored") != len(clips) * scored
            or data.get("acceleration_frames_scored") != len(clips) * acceleration_scored
            or not isinstance(trajectory, dict) or trajectory.get("frames") != len(clips) * (steps + 1)
            or any(not _finite_number(data.get(key)) for key in TRACKING_ERRORS)):
        raise ValueError(f"Fixed-window aggregate coverage is inconsistent in {path}")
    return {"steps": steps, "horizon_s": steps / hz, "start_frame_in_clip": [offsets[i] for i in trial_ids]}


def summarize_evaluation(path: Path, budgets: dict[int, tuple[int, float, int | None]], *,
                         run_path: Path) -> tuple[str, dict, dict]:
    data = json.loads(path.read_text())
    episodes = data.get("episodes", [])
    clips = sorted(episodes, key=lambda row: row["clip"])
    names = [row["clip"] for row in clips]
    if (data.get("case") != "tracking" or data.get("push") is not None or not clips
            or len(set(names)) != len(names) or set(names) != set(data.get("clips", []))
            or data.get("trials") != len(clips) or data.get("resets_during_rollout", 0) != 0):
        raise ValueError(f"Expected an unforced tracking evaluation in {path}")
    window = None
    if "tracking_window" in data:
        window = _window_protocol(data, clips, path)
    elif data.get("completed_clips") != len(clips) or not all(row.get("clip_complete") for row in clips):
        raise ValueError(f"Expected complete clips or a fully scored sampled tracking_window in {path}")

    model = data["model"]
    training = model.get("training", {})
    iteration = model.get("iteration", training.get("iteration"))
    weights = model.get("checkpoint") or training.get("checkpoint") or model.get("onnx")
    weights_path = Path(weights).resolve() if isinstance(weights, str) else None
    if weights_path is None or weights_path.parent != run_path.resolve():
        raise ValueError(f"Evaluated weights {weights!r} in {path} do not belong to training run {run_path}")
    if type(iteration) is not int or iteration not in budgets:
        raise ValueError(f"The evaluated update {iteration} in {path} has no matching training metric row")
    env_steps, elapsed, imagined = budgets[iteration]
    protocol = {
        "scope": "fixed_window" if window is not None else "full_clip",
        "seed": data["seed"], "control_hz": data["control_hz"], "physics_dt_s": data["physics_dt_s"],
        "warmup_excluded_s": data["tracking_init_excluded_s"],
        "fall_definition": data["paper_fall_definition"],
        "clips": [{key: row[key] for key in ("clip", "initial_command_frame", "final_command_frame",
                                            "tracking_frames_scored")}
                  for row in clips],
    }
    if window is not None:
        protocol["window"] = {"steps": window["steps"], "horizon_s": window["horizon_s"]}
        for clip, offset in zip(protocol["clips"], window["start_frame_in_clip"], strict=True):
            clip["start_frame_in_clip"] = offset
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    hz = data["control_hz"]
    fallen = [{"clip": row["clip"], "first_fall_s": row["fall_step"] / hz,
               "first_standing_s": row["standing_step"] / hz if row["standing_step"] >= 0 else None}
              for row in clips if row["fall_step"] >= 0]
    trajectory = data.get("tracking_trajectory", {})
    actual = trajectory.get("actual_pelvis_xy_path_m")
    reference = trajectory.get("reference_pelvis_xy_path_m")
    target_low = trajectory.get("target_low_pose_frames")
    matched_low = trajectory.get("matched_low_pose_frames")
    point = {
        "evaluation": str(path.resolve()), "weights_file": str(weights_path),
        "iteration": iteration, "protocol_sha256": signature, "tracking_scope": protocol["scope"],
        "env_steps": env_steps, "train_seconds": elapsed, "imagined_steps": imagined, "clips": len(clips),
        "mpbpe_mm": data["mpbpe_mm"], "first_falls": fallen,
        "tracking_frames_scored": data.get("tracking_frames_scored"),
        "acceleration_frames_scored": data.get("acceleration_frames_scored"),
        "actual_pelvis_xy_path_m": actual, "reference_pelvis_xy_path_m": reference,
        "pelvis_xy_path_ratio": actual / reference if actual is not None and reference else None,
        "trajectory_frames": trajectory.get("frames"),
        "target_low_pose_frames": target_low, "actual_low_pose_frames": trajectory.get("actual_low_pose_frames"),
        "matched_low_pose_frames": matched_low,
        "target_low_pose_hit_rate": matched_low / target_low if matched_low is not None and target_low else None,
        "unexpected_actual_low_pose_frames": trajectory.get("unexpected_actual_low_pose_frames"),
        "missed_target_low_pose_frames": trajectory.get("missed_target_low_pose_frames"),
    }
    if window is None:
        point.update(clips_with_detected_fall=len(fallen), clips_without_detected_fall=len(clips) - len(fallen))
    else:
        point.update(windows=len(clips), windows_with_detected_fall=len(fallen),
                     windows_without_detected_fall=len(clips) - len(fallen))
    return signature, protocol, point


def match_budgets(points: dict, protocols: dict, requested_steps: list[int], requested_seconds: list[float]) -> list[dict]:
    comparisons = []
    for protocol in protocols:
        ppo, supermimic = ([point for point in points[method] if point["protocol_sha256"] == protocol]
                           for method in ("ppo", "supermimic"))
        if not (ppo and supermimic):
            continue
        exact_steps = sorted({p["env_steps"] for p in ppo} & {p["env_steps"] for p in supermimic})
        shared_seconds = min(max(p["train_seconds"] for p in side) for side in (ppo, supermimic))
        for axis, limits in (("env_steps", requested_steps or exact_steps),
                             ("train_seconds", requested_seconds or [shared_seconds])):
            for limit in sorted(set(limits)):
                match = {"protocol_sha256": protocol, "tracking_scope": protocols[protocol]["scope"],
                         "axis": axis, "budget": limit}
                for method, candidates in (("ppo", ppo), ("supermimic", supermimic)):
                    latest = max((p[axis] for p in candidates if p[axis] <= limit), default=None)
                    under_budget = [p for p in candidates if p[axis] == latest]
                    latest_iteration = max((p["iteration"] for p in under_budget), default=None)
                    match[method] = {"used_budget": latest, "iteration": latest_iteration,
                                     "evaluations": [p["evaluation"] for p in under_budget
                                                     if p["iteration"] == latest_iteration]}
                comparisons.append(match)
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for method in ("ppo", "supermimic"):
        parser.add_argument(f"--{method}-run", type=Path, required=True, help="Directory containing config.json and metrics.jsonl")
        parser.add_argument(f"--{method}-eval", type=Path, nargs="+", required=True,
                            help="Unforced full-clip or --sample-tracking-phase JSON reports from this run")
        parser.add_argument(f"--{method}-rollout-steps", type=int, help="Control steps per environment per training update")
    parser.add_argument("--at-env-steps", type=int, nargs="*", default=[], help="Shared training transition budgets")
    parser.add_argument("--at-train-seconds", type=float, nargs="*", default=[], help="Shared logged training time budgets")
    parser.add_argument("--output", type=Path, help="Write the comparison JSON to a file")
    args = parser.parse_args()
    if any(n < 1 for n in args.at_env_steps) or any(not math.isfinite(s) or s <= 0 for s in args.at_train_seconds):
        parser.error("Training budgets must be positive and finite")

    runs, points, protocols = {}, {}, {}
    for method in ("ppo", "supermimic"):
        overrides = getattr(args, f"{method}_rollout_steps")
        run_path = getattr(args, f"{method}_run")
        runs[method], budgets = read_run(run_path, overrides)
        measured = []
        for report in getattr(args, f"{method}_eval"):
            signature, protocol, point = summarize_evaluation(report, budgets, run_path=run_path)
            protocols[signature] = protocol
            measured.append(point)
        points[method] = sorted(measured, key=lambda p: (p["env_steps"], p["evaluation"]))
    result = {
        "runs": runs, "protocols": protocols, "checkpoints": points,
        "matches": match_budgets(points, protocols, args.at_env_steps, args.at_train_seconds),
        "definitions": {
            "env_steps": "Cumulative physical_steps or env_steps. Legacy PPO uses environments times rollout steps per logged update.",
            "train_seconds": "Cumulative elapsed_s or the sum of per-update seconds through the evaluated checkpoint. See each run for the clock source.",
            "imagined_steps": "Cumulative model-generated steps when logged. This counter does not enter the physical budget.",
            "matches": "Latest evaluated checkpoint at or below the shared budget for an identical tracking protocol, including the sampled phase for each clip. Repeated evaluations are retained.",
            "tracking_scope": "full_clip covers each complete clip. fixed_window covers the declared duration starting at each clip's sampled phase.",
            "pelvis_xy_path_ratio": "Sum of actual horizontal pelvis path lengths divided by the sum of corresponding reference lengths.",
            "target_low_pose_hit_rate": "Fraction of commanded low-pose frames with the same low-pose category in the actual pelvis.",
            "clips_with_detected_fall": "Clips with a recorded fall_step under the benchmark pelvis threshold, including potentially commanded low poses.",
            "windows_with_detected_fall": "Fixed windows with a recorded fall_step under the benchmark pelvis threshold, including potentially commanded low poses.",
        },
    }
    formatted = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(formatted, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            stream.write(formatted)


if __name__ == "__main__":
    main()
