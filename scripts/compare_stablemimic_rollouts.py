"""Make a synchronized two-policy replay from matching real simulation trials."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.append(str(Path(__file__).resolve().parent))
from render_stablemimic_rollout import make_model, mujoco, render_pose  # noqa: E402


def load_trial(path):
    with np.load(path, allow_pickle=False) as archive:
        return json.loads(archive["metadata"].item()), archive["steps"], archive["qpos"], archive["command_frames"]


def compare(args):
    trials = [load_trial(path) for path in (args.first, args.second)]
    meta, steps, first, frames = trials[0]
    other, other_steps, second, other_frames = trials[1]
    for field in ("case", "control_hz", "seed", "joint_names", "motion_manifest_sha256"):
        if meta[field] != other[field]:
            raise ValueError(f"Different {field} in the two recordings")
    for field in ("trial", "clip", "force_vector_world_n"):
        if meta["episode"].get(field) != other["episode"].get(field):
            raise ValueError(f"Different trial {field} in the two recordings")
    if not (np.array_equal(steps, other_steps) and np.array_equal(frames, other_frames)
            and np.allclose(first[0], second[0], atol=1e-5, rtol=0)):
        raise ValueError("Compare trajectories with the same initial pose, command frames and recorded times")
    if args.output.suffix != ".mp4" or args.output.exists():
        raise ValueError("Choose a new .mp4 output")
    if args.poster and (args.poster.suffix != ".png" or args.poster.exists()):
        raise ValueError("Choose a new .png for the comparison frame")
    model = make_model()
    data = mujoco.MjData(model)
    joints = np.array([model.joint(name).qposadr[0] for name in meta["joint_names"]])
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    cam.azimuth, cam.elevation, cam.distance = 38, -19, 2.45
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0
    title = ImageFont.truetype(args.font, 25)
    body = ImageFont.truetype(args.font, 18)
    small = ImageFont.truetype(args.font, 15)
    hz = meta["control_hz"]
    poster_index = int(np.argmin(abs(steps / hz - args.at)))
    labels = (args.first_label, args.second_label)
    colors = ("#78512a", "#16715a")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp, mujoco.Renderer(model, height=322, width=464) as renderer:
        movie = Path(temp) / "comparison.mp4"
        command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-video_size", "960x452", "-framerate", str(hz / 2), "-i", "-", "-an", "-c:v", "libx264",
                   "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
            for i, step in enumerate(steps):
                frame = Image.new("RGB", (960, 452), "#f5f7fa")
                draw = ImageDraw.Draw(frame)
                draw.text((12, 4), args.title, fill="#172536", font=title)
                draw.text((948, 13), f"{step/hz:.2f} s", anchor="ra", fill="#172536", font=body)
                for j, (pose, trial) in enumerate(((first[i], meta), (second[i], other))):
                    x = 12 + 472 * j
                    cam.lookat[2] = max(0.25, pose[2] - 0.02)
                    frame.paste(render_pose(renderer, model, data, cam, opt, pose, joints), (x, 83))
                    draw.text((x, 44), labels[j], fill=colors[j], font=body)
                    ep = trial["episode"]
                    note = "尚未达到连续站稳"
                    if 0 <= ep["resumption_step"] <= step:
                        note = f'已于 {ep["resumption_step"]/hz:.2f} s 接回原舞蹈'
                    elif 0 <= ep["standing_step"] <= step:
                        note = f'已于 {ep["standing_step"]/hz:.2f} s 站稳'
                    draw.text((x, 413), f"骨盆 {pose[2]:.2f} m  ·  {note}", fill=colors[j], font=small)
                if args.poster and i == poster_index:
                    args.poster.parent.mkdir(parents=True, exist_ok=True)
                    frame.save(args.poster)
                pipe.stdin.write(frame.tobytes())
            pipe.stdin.close()
            if pipe.wait():
                raise RuntimeError("Comparison video encoding failed")
        movie.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--first-label", required=True)
    parser.add_argument("--second-label", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--poster", type=Path)
    parser.add_argument("--at", type=float, default=5.5)
    compare(parser.parse_args())
