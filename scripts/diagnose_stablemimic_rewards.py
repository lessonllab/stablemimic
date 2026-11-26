"""Audit the paper nominal reward on matched unforced tracking windows."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import torch

# Installed rsl_rl must take precedence over AMP_mjlab's older vendored tree.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from stablemimic import task  # noqa: E402
from stablemimic.benchmark import WARMUP_TICKS, evaluate  # noqa: E402
from stablemimic.cli import EXTENDED_DATA, _actor, _load_actor, _paths  # noqa: E402
from stablemimic.model_experiment import DEFAULT_OFFICIAL  # noqa: E402
from stablemimic.native_teacher import NativeTeacher  # noqa: E402


COMPONENTS = ("root_position", "root_orientation", "body_position", "body_orientation",
              "linear_velocity", "angular_velocity", "action_rate", "joint_limit", "power", "self_collision")
GAMMA = 0.99


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class RewardAudit:
    def __init__(self, env, actor, steps: int):
        self.env, self.actor, self.task = env, actor, task.reference(env)
        shape = (steps, env.num_envs)
        self.terms = torch.empty((*shape, len(COMPONENTS)), device=env.device)
        self.kernel = torch.empty(shape, device=env.device)
        self.raw = torch.empty(shape, device=env.device)
        self.managed = torch.empty(shape, device=env.device)
        self.training_fall = torch.empty(shape, device=env.device, dtype=torch.bool)
        self.nominal = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.step = 0
        self.initial = None

    def routing(self, obs):
        if self.initial is None:
            data = self.task.robot.data
            self.initial = torch.cat((data.root_link_pos_w, data.root_link_quat_w, data.joint_pos,
                                      data.root_link_lin_vel_w, data.root_link_ang_vel_w, data.joint_vel), dim=-1)
        return self.actor.routing(obs)

    @contextmanager
    def record(self):
        original_score_step = self.task.score_step
        original_compute = self.env.reward_manager.compute
        original_reward = self.task.reward

        def score_step():
            data = self.task.robot.data
            rows, frame = self.task.body_rows, self.task.track_frame
            origins = self.env.scene.env_origins
            pos, quat = data.body_link_pos_w[:, rows], data.body_link_quat_w[:, rows]
            lin, ang = data.body_link_lin_vel_w[:, rows], data.body_link_ang_vel_w[:, rows]
            target = [values[frame] for values in self.task.tracking.body]
            offset = torch.cat((self.task.xy, origins[:, 2:]), dim=-1)
            terms = task._kernel_terms(pos, quat, lin, ang, *target, offset, self.nominal)
            deductions = task._tracking_regularizers(self.env, self.task.robot)
            score = task._sum_kernel_terms(terms)
            reward = task._regularized_tracking_reward(score, 1.0, deductions)
            self.kernel[self.step] = score
            self.raw[self.step] = reward
            self.terms[self.step] = torch.stack((*terms, *(-value for value in deductions)), dim=-1)
            commanded = self.task.tracking.states[frame]
            fell = task.falling(pos[:, 0] - origins, task._up(quat[:, 0]))
            commanded_low = task.falling(commanded[:, :3], task._up(commanded[:, 3:7]))
            self.training_fall[self.step] = fell & ~commanded_low
            self.step += 1
            terminal = original_score_step()
            self.task.reward = reward
            return terminal

        def compute(dt):
            result = original_compute(dt)
            self.managed[self.step - 1] = result
            return result

        self.task.score_step = score_step
        self.env.reward_manager.compute = compute
        try:
            yield
        finally:
            del self.task.score_step
            del self.env.reward_manager.compute
            self.task.reward = original_reward

    def validate(self) -> dict:
        if self.step != len(self.terms) or not torch.isfinite(self.terms).all():
            raise ValueError("Reward audit did not record one finite set of components per step")
        torch.testing.assert_close(self.terms.double().sum(-1), self.raw.double(), atol=2e-6, rtol=0)
        weight = self.env.cfg.rewards["stable_mimic"].weight
        dt_scale = self.env.step_dt if self.env.cfg.scale_rewards_by_dt else 1.0
        expected = self.raw * weight * dt_scale
        torch.testing.assert_close(self.managed, expected, atol=1e-7, rtol=0)
        nonzero = self.raw.abs() > 1e-5
        scale = self.managed[nonzero] / self.raw[nonzero]
        return {"entries": self.raw.numel(), "scale_by_control_dt": self.env.cfg.scale_rewards_by_dt,
                "reward_manager_term_weight": weight, "expected_uniform_scale": dt_scale * weight,
                "min_managed_to_raw": float(scale.min()), "max_managed_to_raw": float(scale.max()),
                "raw_from_parts_max_abs_error": float((self.terms.double().sum(-1) - self.raw).abs().max()),
                "manager_scaling_max_abs_error": float((self.managed - expected).abs().max())}


def _window_identity(report: dict) -> dict:
    return {"tracking_window": report["tracking_window"], "control_hz": report["control_hz"],
            "physics_dt_s": report["physics_dt_s"],
            "commands": [[e["clip"], e["initial_command_frame"], e["final_command_frame"]]
                         for e in report["episodes"]]}


def _reward_summary(terms, kernel, reward, managed, cutoff: torch.Tensor, subset: list[int]) -> dict:
    time = torch.arange(len(terms), device=terms.device)
    valid = time[:, None] < cutoff[None, subset]
    step_discount = GAMMA ** time.double()
    returns = (managed[:, subset].double() * valid * step_discount[:, None]).sum(0)
    raw = reward[:, subset][valid].double()
    parts = terms[:, subset, :][valid].double().mean(0)
    return {"control_samples": int(valid.sum()), "raw_reward_mean_per_step": float(raw.mean()),
            "raw_kernel_mean_per_step": float(kernel[:, subset][valid].double().mean()),
            "raw_components_mean_per_step": dict(zip(COMPONENTS, parts.tolist(), strict=True)),
            "managed_reward_mean_per_step": float(managed[:, subset][valid].double().mean()),
            "managed_discounted_return_mean_per_window": float(returns.mean())}


def _summarize(audit: RewardAudit, report: dict, first_fall: torch.Tensor, common: torch.Tensor) -> dict:
    episodes = report["episodes"]
    groups = {"all": list(range(len(episodes)))}
    for family in ("dance", "walk", "run"):
        indices = [i for i, row in enumerate(episodes) if row["clip"].startswith(family)]
        if indices:
            groups[family] = indices
    full = torch.full_like(first_fall, len(audit.terms))
    signals = (audit.terms, audit.kernel, audit.raw, audit.managed)

    def summarize_reward(indices):
        return {name: _reward_summary(*signals, stop, indices) for name, stop in
                (("full_window", full), ("own_training_prefix", first_fall), ("common_prefix", common))}

    aggregate = {}
    for group, indices in groups.items():
        rows = [episodes[i] for i in indices]
        path = sum(row["tracking_trajectory"]["actual_pelvis_xy_path_m"] for row in rows)
        reference = sum(row["tracking_trajectory"]["reference_pelvis_xy_path_m"] for row in rows)
        aggregate[group] = {
            "windows": len(rows), "first_fall_threshold_windows": sum(r["fall_step"] >= 0 for r in rows),
            "would_terminate_for_fall_windows": int(audit.training_fall[:, indices].any(0).sum()),
            "mpbpe_mm": sum(r["tracking_errors"]["mpbpe_mm"] * r["tracking_frames_scored"] for r in rows)
            / sum(r["tracking_frames_scored"] for r in rows),
            "actual_pelvis_xy_path_m": path, "reference_pelvis_xy_path_m": reference,
            "pelvis_xy_path_ratio": path / reference if reference else None,
            **summarize_reward(indices),
        }
    for i, row in enumerate(episodes):
        fall = int(first_fall[i]) if bool(audit.training_fall[:, i].any()) else None
        row["first_unexpected_fall_at_training_step"] = fall
        row["first_unexpected_fall_at_training_s"] = fall / report["control_hz"] if fall is not None else None
        row["common_prefix_steps"] = int(common[i])
        row["rewards"] = summarize_reward([i])
    return aggregate


def _save_recording(path: Path, result: dict, model: dict, manifest_hash: str) -> None:
    recording = result.pop("_recording")
    trial = recording.pop("trial")
    meta = {"version": 1, "environment": "nominal mjlab Unitree G1", "case": "tracking",
            "seed": result["seed"], "batch_size": result["trials"], "control_hz": result["control_hz"],
            "physics_dt_s": result["physics_dt_s"], "joint_names": recording.pop("joint_names"),
            "episode": result["episodes"][trial], "push": None, "model": model,
            "motion_manifest_sha256": manifest_hash}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(meta), **recording)
    result["rollout_recording"] = {"path": str(path), "trial": trial, "samples": len(recording["steps"])}


def run(args) -> dict:
    if args.output.exists():
        raise FileExistsError(args.output)
    weights = {"ppo_6000": args.ppo_6000.resolve(strict=True), "ppo_10000": args.ppo_10000.resolve(strict=True),
               "teacher_8000": args.native_teacher.resolve(strict=True)}
    data = args.data.resolve()
    filenames, _ = _paths(data, "train", False, recovery_required=False)
    if len(filenames) != 21:
        raise ValueError("Expected the same 21 training motion clips")
    manifest_hash = _sha256(data / "manifest.json")
    expectation = _window_identity(json.loads(args.fixture.read_text())) if args.fixture else None
    outputs, first_falls = {}, []
    initial = None
    env = task.make_env(filenames, [], num_envs=len(filenames), device=args.device, seed=args.seed,
                        mode="tracking", variant="paper", evaluation=True)
    try:
        observations, _ = env.reset()
        if env.reward_manager.active_terms != ["stable_mimic"]:
            raise ValueError("Expected the single paper reward manager term")
        manager_source = Path(inspect.getfile(type(env.reward_manager))).resolve()
        for name, checkpoint in weights.items():
            if name.startswith("teacher"):
                actor = NativeTeacher.from_checkpoint(env, checkpoint, official_src=args.official_src)
                model = {**actor.provenance, "weights": "native_supermimic_teacher"}
            else:
                actor = _actor(observations, env.device).eval()
                saved = _load_actor(actor, checkpoint)
                model = {"checkpoint": str(checkpoint), "iteration": saved["iteration"],
                         "initialization": saved["initialization"], "weights": "local_checkpoint",
                         "sha256": _sha256(checkpoint)}
                config = json.loads((checkpoint.parent / "config.json").read_text())
                model["training_task_sha256"] = config.get("source_sha256", {}).get("task.py")
            print(f"Replaying {name} with {len(filenames)} matched windows", flush=True)
            audit = RewardAudit(env, actor, args.steps)
            with audit.record():
                result = evaluate(env, audit, "tracking", steps=args.steps, seed=args.seed, sample_tracking_phase=True,
                                  record_worst_tracking=args.record_dir is not None)
            fixture = _window_identity(result)
            if expectation is not None and fixture != expectation:
                raise ValueError(f"Window protocol mismatch for {name}")
            expectation = fixture
            if initial is not None and not torch.equal(audit.initial, initial):
                raise ValueError(f"Initial physical state changed for {name}")
            initial = audit.initial
            result["model"] = model
            result["reward_manager_verification"] = audit.validate()
            time = torch.arange(1, len(audit.terms) + 1, device=env.device)[:, None]
            first = torch.where(audit.training_fall, time, len(audit.terms)).amin(0)
            first_falls.append(first)
            outputs[name] = (audit, result)
            if args.record_dir is not None:
                _save_recording(args.record_dir.resolve() / f"{name}_worst.npz", result, model, manifest_hash)
        common = torch.stack(first_falls).amin(0)
        results = {}
        for (name, (audit, report)), first in zip(outputs.items(), first_falls, strict=True):
            report["groups"] = _summarize(audit, report, first, common)
            results[name] = report
    finally:
        env.close()

    return {
        "protocol": expectation, "identical_initial_physical_state": True, "device": args.device,
        "motion_manifest_sha256": manifest_hash, "motion_files": filenames,
        "task_source": {"file": task.__file__, "sha256": _sha256(Path(task.__file__))},
        "reward_manager_source": {"file": str(manager_source), "sha256": _sha256(manager_source)},
        "reward_definitions": {
            "nominal": "Original paper Stage TRACKING with kernel weight 1.0 and four signed deductions. Uses live reference XY.",
            "sampling": ("Same pre-forward state and advancing command t as StableReference.score_step, after four physics "
                         "substeps. All executed steps scored, including the benchmark's tracking warmup."),
            "full_window": ("All executed steps in the unforced benchmark. The benchmark continues after falls and can "
                            "realign on standing."),
            "own_training_prefix": ("Through the first fall that would terminate original PPO tracking, inclusive. "
                                    "Commanded low poses alone do not terminate."),
            "common_prefix": ("Each clip uses the shortest training prefix among the three rollouts, with exact "
                              "matching time support."),
            "discount": GAMMA,
            "discounted_return": "Realized scaled rewards from the reset, with no critic bootstrap, then averaged across windows.",
            "path": "Benchmark's full-window actual and reference horizontal pelvis path sums, divided within each group.",
        },
        "policies": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo-6000", type=Path, required=True)
    parser.add_argument("--ppo-10000", type=Path, required=True)
    parser.add_argument("--native-teacher", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=EXTENDED_DATA)
    parser.add_argument("--official-src", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=85419)
    parser.add_argument("--fixture", type=Path, help="Require the sampled protocol from this tracking report")
    parser.add_argument("--record-dir", type=Path, help="Save each checkpoint's actual worst-MPBPE trial for replay")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= WARMUP_TICKS:
        parser.error(f"The tracking window must exceed the {WARMUP_TICKS}-step warmup")
    if args.record_dir is not None:
        for name in ("ppo_6000", "ppo_10000", "teacher_8000"):
            path = args.record_dir / f"{name}_worst.npz"
            if path.exists() or path.resolve() == args.output.resolve():
                raise FileExistsError(path)
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
