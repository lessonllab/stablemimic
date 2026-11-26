"""Prepare the LAFAN1 tracking expansion and its action-family holdout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from stablemimic.motions import FPS, _read


DANCE_FAMILIES = {"dance1": (1, 2, 3), "dance2": (1, 2, 3, 4, 5)}
TRAIN_LOCOMOTION_FAMILIES = {
    "walk1": (1, 2, 5),
    "walk2": (1, 3, 4),
    "walk3": (1, 2, 3, 4, 5),
    "run1": (2, 5),
}
HOLDOUT_FAMILIES = {"walk4": (1,), "run2": (1, 4)}
TRAINING_GROUPS = ("dance", "walk", "run")
RECOVERY_CLIPS = 92


def _entries(families: dict[str, tuple[int, ...]]) -> list[tuple[str, str, int]]:
    return sorted((f"{family}_subject{subject}.npz", family, subject)
                  for family, subjects in families.items() for subject in subjects)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _copy_motion(path: Path, target: Path, joint_names: list[str]) -> dict:
    data = _read(path, joint_names)
    with np.load(path, allow_pickle=False) as archive:
        if archive["joint_names"].tolist() != joint_names:
            raise ValueError(f"{path} does not use the prepared G1 joint order")
        fallen_frame = int(archive["fallen_frame"].item()) if "fallen_frame" in archive else -1
    frames = len(data["joint_pos"])
    if not -1 <= fallen_frame < frames:
        raise ValueError(f"{path} has a fallen frame outside its frame range")
    copyfile(path, target)
    return {"file": path.name, "frames": frames, "fallen_frame": fallen_frame, "sha256": _digest(target)}


def _prepare(base: Path, source: Path, output: Path) -> dict:
    base_manifest = base / "manifest.json"
    original = json.loads(base_manifest.read_text())
    joint_names = original["joint_names"]
    if original["fps"] != FPS or len(joint_names) != 29 or len(set(joint_names)) != 29:
        raise ValueError("The base dataset must use the prepared 29-DoF G1 at 50 Hz")

    dance = _entries(DANCE_FAMILIES)
    if {row["file"] for row in original["tracking"]} != {name for name, _, _ in dance}:
        raise ValueError("The base dataset must contain the eight prepared StableMimic dances")
    recovery = {row["file"]: row for row in original["recovery"]}
    if len(recovery) != RECOVERY_CLIPS or len(original["recovery"]) != RECOVERY_CLIPS:
        raise ValueError(f"The base dataset must contain {RECOVERY_CLIPS} distinct recovery clips")

    report = {
        "version": 1,
        "fps": FPS,
        "joint_names": joint_names,
        "source": str(source),
        "base_dataset": str(base),
        "base_manifest_sha256": _digest(base_manifest),
        "tracking": [],
        "holdout": [],
        "splits": {"train": [], "seen-dance": [], "seen-locomotion": [], "unseen-locomotion": []},
        "training_groups": list(TRAINING_GROUPS),
        "training_group_index": [],
    }
    train = sorted(dance + _entries(TRAIN_LOCOMOTION_FAMILIES))
    offset = 0
    for folder, entries in (("tracking", train), ("holdout", _entries(HOLDOUT_FAMILIES))):
        (output / folder).mkdir()
        for name, family, subject in entries:
            group = family.rstrip("0123456789")
            library = base / "tracking" if group == "dance" else source
            path = f"{folder}/{name}"
            record = _copy_motion(library / name, output / path, joint_names)
            if record["fallen_frame"] != -1:
                raise ValueError(f"Tracking motion {name} has a fallen-frame marker")
            record.update(family=family, subject=subject, group=group)
            report[folder].append(record)
            if folder == "tracking":
                record.update(start_frame=offset, end_frame=offset + record["frames"])
                offset = record["end_frame"]
                report["training_group_index"].append(TRAINING_GROUPS.index(group))
                report["splits"]["train"].append(path)
                report["splits"]["seen-dance" if group == "dance" else "seen-locomotion"].append(path)
            else:
                report["splits"]["unseen-locomotion"].append(path)

    for folder in ("recovery", "recovery_raw"):
        inputs = {path.name for path in (base / folder).glob("*.npz")}
        if inputs != set(recovery):
            raise ValueError(f"{base / folder} must match the prepared recovery manifest")
        (output / folder).mkdir()
        report[folder] = []
        for name, original_record in sorted(recovery.items()):
            record = _copy_motion(base / folder / name, output / folder / name, joint_names)
            if record["fallen_frame"] != original_record["fallen_frame"] or record["fallen_frame"] < 0:
                raise ValueError(f"{base / folder / name} does not match its recovery marker")
            if record["frames"] != original_record["end"] - original_record["start"]:
                raise ValueError(f"{base / folder / name} does not match its recovery duration")
            report[folder].append({**original_record, **record})

    (output / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def prepare_dataset(base: Path, source: Path, output: Path) -> dict:
    """Publish a new dataset with unchanged motion files and explicit named splits."""
    base, source, output = (path.resolve() for path in (base, source, output))
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(base) or output.is_relative_to(source):
        raise ValueError("The expanded dataset must be outside both input datasets")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".prepare-stablemimic-locomotion-") as directory:
        staging = Path(directory) / "motions"
        staging.mkdir()
        report = _prepare(base, source, staging)
        staging.rename(output)
    return report


def motion_files(dataset: Path, split: str) -> list[str]:
    """Return named-split paths in MotionBank order."""
    dataset = dataset.resolve()
    manifest = json.loads((dataset / "manifest.json").read_text())
    if split not in manifest["splits"]:
        raise ValueError(f"Unknown locomotion split {split!r}")
    paths = [dataset / name for name in manifest["splits"][split]]
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError(f"Missing motion files for {split!r} in {dataset}")
    return [str(path) for path in paths]


def training_group_index(dataset: Path) -> list[int]:
    """Map sorted training clip IDs to dance, walk, and run group IDs."""
    manifest = json.loads((dataset / "manifest.json").read_text())
    return manifest["training_group_index"]
