"""Continue a local PPO run to a wall-clock deadline and benchmark its checkpoints."""

import argparse
from collections import deque
from datetime import datetime
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict", "failure_count"):
        if key not in state or state[key] is None:
            raise ValueError(f"Incomplete PPO checkpoint {path}: missing {key}")
    return int(state["iteration"])


def train_args(parent, new_run, source, interval, deadline, *, initialize=False):
    options = dict(parent["options"])
    for name in ("command", "run", "resume", "initialize_checkpoint", "initialize_onnx",
                 "inherit_optimizer", "iterations", "save_every", "snapshot_every", "stop_at"):
        options.pop(name, None)
    load_flag = "--initialize-checkpoint" if initialize else "--resume"
    args = ["train", "--run", str(new_run), load_flag, str(source),
            "--iterations", "1000000", "--stop-at", deadline,
            "--save-every", str(interval), "--snapshot-every", str(interval)]
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif value is not None:
            args.extend([flag, str(value)])
    return args


def launch(command, log, *, cpu_only=False):
    with log.open("ab", buffering=0) as stream:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="") if cpu_only else None
        return subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=env)


def wait_for_exit(process, seconds):
    try:
        return process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait()


def active_parent(directory):
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = [os.fsdecode(x) for x in cmdline.read_bytes().split(b"\0") if x]
            if ("train" in argv and "--run" in argv and any(Path(a).name == "run_stablemimic.py" for a in argv)
                    and (cmdline.parent / "cwd" / argv[argv.index("--run") + 1]).resolve() == directory):
                return cmdline.parent.name
        except (OSError, IndexError):
            continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=4000)
    parser.add_argument("--beyondmimic-data", type=Path,
                        help="Branch into unperturbed tracking of the expanded dance, walk and run split")
    args = parser.parse_args()
    if (args.until.utcoffset() is None or args.until.timestamp() <= time.time()
            or args.checkpoint_every < 1):
        parser.error("Use a future timezone-qualified deadline and positive checkpoint interval")
    parent = args.parent_run.resolve(strict=True)
    if owner := active_parent(parent):
        raise RuntimeError(f"Parent trainer {owner} still owns {parent}; finish its current update before continuing")
    source = parent / "latest.pt"
    initial = checkpoint(source)
    cfg = json.loads((parent / "config.json").read_text())
    if cfg["options"]["command"] != "train" or cfg["initialization"] is not None:
        raise ValueError("This experiment extends the local from-scratch PPO training lineage")
    if args.beyondmimic_data:
        data = args.beyondmimic_data.resolve(strict=True)
        if not (data / "manifest.json").is_file():
            raise ValueError("Expected a prepared locomotion library")
        cfg["options"].update(data=str(data), motion="train", mode="tracking", variant="paper",
                              matched_tracking=True, beyondmimic_tracking=True,
                              tracking_episode_steps=1000, tracking_sample_fraction=1.0,
                              learning_rate=0.0003, live_falls=False, push_curriculum=False)
    out = args.run.resolve()
    out.mkdir(parents=True, exist_ok=False)
    resume = out / f"parent_{initial}.pt"
    try:
        resume.hardlink_to(source)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, resume)
    if checkpoint(resume) != initial:
        raise ValueError("Stop the parent training cleanly before resuming its checkpoint")
    snapshot = out / "source"
    shutil.copytree(ROOT / "stablemimic", snapshot / "stablemimic",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (snapshot / "scripts").mkdir()
    for script in ("run_stablemimic.py", Path(__file__).name):
        shutil.copy2(ROOT / "scripts" / script, snapshot / "scripts" / script)
    cli = [sys.executable, "-I", "-u", str(snapshot / "scripts/run_stablemimic.py")]
    (out / "checks").mkdir()
    status = {"status": "starting", "deadline": args.until.isoformat(), "parent_run": str(parent),
              "parent_iteration": initial, "parent_sha256": hashlib.sha256(resume.read_bytes()).hexdigest(),
              "checkpoint_interval": args.checkpoint_every, "segments": [], "checks": []}
    branch = bool(args.beyondmimic_data)
    evaluation_seed = 85419 if branch else cfg["options"]["seed"]
    status["evaluation_seed"] = evaluation_seed
    if branch:
        status.update(method="BeyondMimic-inspired nominal tracking PPO", iteration_origin="new tracking phase",
                      training_split="train", tracking_episode_steps=1000, tracking_sample_fraction=1.0)
    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    deadline = args.until.timestamp()
    training = evaluation = None
    segment = None
    evaluation_record = None
    seen = set()
    queue = deque()
    cases = ("windows", "tracking", "holdout", "static") if branch else ("tracking", "static")
    if branch:
        queue.extend((0, resume, case, 1) for case in cases)
    expected_stop = False
    try:
        while not stopped and time.time() < deadline:
            if training is None or training.poll() is not None:
                if training is not None and segment is not None:
                    status["segments"][-1]["exit_code"] = training.returncode
                    if len(status["segments"]) >= 3:
                        raise RuntimeError("Training exited early three times; see the phase logs")
                    latest = segment / "latest.pt"
                    if latest.exists():
                        checkpoint(latest)
                        resume = latest
                segment = out / f"training_{len(status['segments']) + 1:02d}"
                initialize = branch and resume.parent == out
                command = cli + train_args(cfg, segment, resume, args.checkpoint_every, args.until.isoformat(),
                                           initialize=initialize)
                training = launch(command, segment.with_suffix(".log"))
                status["segments"].append({"run": str(segment), "pid": training.pid,
                                           "resume": str(resume), "command": command})
                status["status"] = "training"
                write_json(out / "status.json", status)
            for model in sorted(out.glob("training_*/model_*.pt"), key=lambda p: int(p.stem[6:])):
                number = int(model.stem[6:])
                if number not in seen:
                    seen.add(number)
                    queue.extend((number, model, case, 1) for case in cases)
            if evaluation is not None and evaluation.poll() is not None:
                evaluation_record["exit_code"] = evaluation.returncode
                if evaluation.returncode and evaluation_record["attempt"] == 1:
                    queue.append((evaluation_record["iteration"], Path(evaluation_record["checkpoint"]),
                                  evaluation_record["case"], 2))
                evaluation = None
                write_json(out / "status.json", status)
            if evaluation is None and queue:
                number, model, case, attempt = queue.popleft()
                suffix = "" if attempt == 1 else f"_retry{attempt}"
                destination = out / "checks" / f"{number}_{case}{suffix}"
                # Baseline validation uses the same full dance bank, no pushes, and no resets.
                motion = {"windows": "train", "holdout": "unseen-locomotion"}.get(case, "all")
                extra = ["--num-envs", "92", "--record-first-failure"] if case == "static" else ["--record-worst-tracking"]
                if case == "windows":
                    extra.extend(["--steps", "1000", "--sample-tracking-phase"])
                benchmark_case = "static" if case == "static" else "tracking"
                command = cli + ["benchmark", "--case", benchmark_case, "--motion", motion, "--device", "cpu",
                    "--data", cfg["options"]["data"], "--seed", str(evaluation_seed), "--checkpoint", str(model),
                    "--output", str(destination.with_suffix(".json")), "--record-rollout", str(destination.with_suffix(".npz")), *extra]
                evaluation = launch(command, destination.with_suffix(".log"), cpu_only=True)
                evaluation_record = {"iteration": number, "case": case, "attempt": attempt, "checkpoint": str(model),
                                     "result": str(destination.with_suffix(".json"))}
                status["checks"].append(evaluation_record)
                write_json(out / "status.json", status)
            time.sleep(min(5, max(0, deadline - time.time())))
        expected_stop = True
    finally:
        if training is not None and training.poll() is None:
            training.terminate()  # StableMimic finishes this PPO update and atomically saves it.
        if evaluation is not None:
            if evaluation.poll() is None:
                evaluation.terminate()
            evaluation_record["exit_code"] = wait_for_exit(evaluation, 5)
        if training is not None and segment is not None:
            status["segments"][-1]["exit_code"] = wait_for_exit(training, 60)
            latest = segment / "latest.pt"
            if latest.is_file():
                final = checkpoint(latest)
                model = segment / f"model_{final}.pt"
                if not model.exists():
                    model.hardlink_to(latest)
                status.update(final_iteration=final, final_checkpoint=str(model))
            else:
                status.update(final_iteration=checkpoint(resume), final_checkpoint=str(resume))
        evaluated = {(r["iteration"], r["case"]) for r in status["checks"] if r.get("exit_code") == 0}
        status["checks_pending_at_stop"] = [
            {"checkpoint": str(model), "case": case}
            for model in sorted(out.glob("training_*/model_*.pt"), key=lambda p: int(p.stem[6:]))
            for case in cases if (int(model.stem[6:]), case) not in evaluated
        ]
        status["status"] = ("stopped_on_request" if stopped else "finished") if expected_stop else "failed"
        status["finished_at"] = datetime.now(args.until.tzinfo).isoformat()
        write_json(out / "status.json", status)


if __name__ == "__main__":
    main()
