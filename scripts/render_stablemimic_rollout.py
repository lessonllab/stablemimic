"""Render a recorded StableMimic trial in separate views or one fixed world view."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 960, 536
VIEW_WIDTH, VIEW_HEIGHT = 450, 340
LEFT, RIGHT, TOP = 24, 486, 100
INK, MUTED, BLUE = "#172536", "#46576c", "#165c94"
AMBER, RED, TEAL, GREEN = "#a45607", "#a43437", "#166f79", "#267343"
REFERENCE_PREFIX = "ref_"


def make_model(shared: bool = False) -> mujoco.MjModel:
    spec = get_spec()
    if shared:
        ghost = get_spec()
        for light in tuple(ghost.lights):
            ghost.delete(light)
        spec.attach(ghost, prefix=REFERENCE_PREFIX, frame=spec.worldbody.add_frame())
    spec.add_texture(name="replay_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=64, height=64,
                     rgb1=[0.39, 0.48, 0.59], rgb2=[0.80, 0.86, 0.91])
    spec.add_texture(name="replay_floor", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=128, height=128,
                     rgb1=[0.72, 0.79, 0.84], rgb2=[0.86, 0.90, 0.93])
    mat = spec.add_material(name="replay_ground", texrepeat=[2.0, 2.0], texuniform=True, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "replay_floor"
    spec.worldbody.add_geom(name="replay_plane", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, 0.1], material=mat.name)
    model = spec.compile()
    if shared:
        model.vis.global_.offwidth = WIDTH - 2 * LEFT
    model.vis.headlight.ambient[:] = [0.44, 0.45, 0.47]
    model.vis.headlight.diffuse[:] = [0.54, 0.54, 0.55]
    return model


def _update_scene(renderer, model, data, camera, options):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    renderer.update_scene(data, camera, options)


def _scene_connector(scene, first, second, width, rgba, kind):
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), first, np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(geom, kind, width, first, second)
    scene.ngeom += 1


def _mark_push(scene, model, data, direction):
    if direction is not None:
        center = data.xipos[model.body("torso_link").id]
        _scene_connector(scene, center - 0.58 * direction, center + 0.54 * direction, 0.039,
                         [1.0, 0.43, 0.07, 1.0], mujoco.mjtGeom.mjGEOM_ARROW)


def render_pose(renderer, model, data, camera, options, pose, joint_addresses, *, reference=False, push=None):
    data.qpos[:7] = pose[:7]
    data.qpos[joint_addresses] = pose[7:]
    camera.lookat[:2] = pose[:2]
    _update_scene(renderer, model, data, camera, options)
    scene = renderer.scene
    if reference:
        for geom in scene.geoms[:scene.ngeom]:
            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and model.geom_bodyid[geom.objid] != 0:
                geom.rgba[:3] = 0.60 * geom.rgba[:3] + 0.40 * np.array([0.11, 0.57, 0.95])
    _mark_push(scene, model, data, push)
    return Image.fromarray(renderer.render())


def _fit_shared_camera(camera, model, qpos, target):
    points = np.vstack((qpos[:, :2], target[:, :2], [0.0, 0.0]))
    path = target[-1, :2] - target[0, :2]
    if np.linalg.norm(path) > 0.5:
        camera.azimuth = np.degrees(np.arctan2(path[1], path[0])) + 90.0
    camera.elevation = -27.0
    angle = np.radians(camera.azimuth)
    depth_axis = np.array([np.cos(angle), np.sin(angle)])
    side_axis = np.array([-np.sin(angle), np.cos(angle)])
    depth, side = points @ depth_axis, points @ side_axis
    camera.lookat[:2] = depth_axis * (depth.min() + depth.max()) / 2 + side_axis * (side.min() + side.max()) / 2
    camera.lookat[2] = 0.54
    depth_half, side_half = np.ptp(depth) / 2, np.ptp(side) / 2
    elevation = np.radians(abs(camera.elevation))
    scale = np.tan(np.radians(model.vis.global_.fovy / 2))
    aspect = (WIDTH - 2 * LEFT) / VIEW_HEIGHT
    camera.distance = max((side_half + 0.8) / (aspect * scale),
                          (depth_half * np.sin(elevation) + 0.95) / scale) + depth_half * np.cos(elevation)


def _render_shared(renderer, model, data, camera, options, pose, target, joints, ref_joints, ref_base, push):
    data.qpos[:7] = pose[:7]
    data.qpos[joints] = pose[7:]
    data.qpos[ref_base:ref_base + 7] = target[:7]
    data.qpos[ref_joints] = target[7:]
    _update_scene(renderer, model, data, camera, options)
    scene = renderer.scene
    ghost_start = model.body(f"{REFERENCE_PREFIX}pelvis").id
    for geom in scene.geoms[:scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and model.geom_bodyid[geom.objid] >= ghost_start:
            geom.rgba[:] = [0.10, 0.49, 0.87, 0.48]

    floor_kind = mujoco.mjtGeom.mjGEOM_CAPSULE
    origin = np.array([0.0, 0.0, 0.024])
    _scene_connector(scene, origin, origin + [0.48, 0.0, 0.0], 0.019, [0.80, 0.16, 0.18, 1.0], floor_kind)
    _scene_connector(scene, origin, origin + [0.0, 0.48, 0.0], 0.019, [0.13, 0.59, 0.29, 1.0], floor_kind)
    actual_xy, target_xy = np.array([*pose[:2], 0.024]), np.array([*target[:2], 0.024])
    if np.linalg.norm(actual_xy - target_xy) > 1e-6:
        _scene_connector(scene, actual_xy, target_xy, 0.017, [0.88, 0.46, 0.08, 1.0], floor_kind)
    for marker, color in ((actual_xy, [0.98, 0.98, 0.98, 1.0]), (target_xy, [0.06, 0.37, 0.85, 1.0])):
        _scene_connector(scene, marker, marker + [0.0, 0.0, 0.055], 0.044, color, floor_kind)
    _mark_push(scene, model, data, push)
    return Image.fromarray(renderer.render())


def keyframes(record: Path, output: Path, times: list[float]) -> None:
    """Show two viewpoints of each recorded pose for inspecting physical failures."""
    if output.suffix.lower() != ".png" or not times:
        raise ValueError("Use a .png output and at least one frame time")
    if output.exists():
        raise FileExistsError(output)
    with np.load(record, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        seconds = archive["steps"] / meta["control_hz"]
        actual = archive["qpos"]
        target = archive["reference_qpos"]
    if any(not np.isfinite(t) or t < 0 or t > seconds[-1] for t in times):
        raise ValueError(f"Frame times must be between 0 and {seconds[-1]:g} s")
    model = make_model()
    data = mujoco.MjData(model)
    joints = np.array([model.joint(name).qposadr[0] for name in meta["joint_names"]])
    cam, options = mujoco.MjvCamera(), mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    width, height = 320, 238
    strip = Image.new("RGB", (width * len(times), 3 * height + 82), "#f6f8fa")
    draw = ImageDraw.Draw(strip)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    trial = meta["episode"]
    if meta["case"] == "tracking":
        status = "fall observed" if trial["fall_step"] >= 0 else "no fall observed"
    else:
        status = "passed" if trial["success"] else "failed"
    draw.text((10, 7), f"{trial['clip']}  /  {meta['case']} trial {trial['trial']} ({status})", fill=INK, font=font)
    cam.distance = 2.05
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for col, t in enumerate(times):
            idx = int(np.argmin(np.abs(seconds - t)))
            pose, ref = actual[idx], target[idx]
            x = col * width
            draw.text((x + 9, 32), f"{seconds[idx]:.2f} s   /   pelvis {pose[2]:.2f} m", fill=INK, font=font)
            for row, (azimuth, elevation, sample, label) in enumerate((
                (128, -14, pose, "Simulated"),
                (38, -25, pose, "Simulated / rotated 90 deg"),
                (128, -14, ref, "Advancing reference"),
            )):
                y = 58 + row * (height + 8)
                cam.azimuth, cam.elevation = azimuth, elevation
                cam.lookat[2] = max(0.22, sample[2] - 0.03)
                strip.paste(render_pose(renderer, model, data, cam, options, sample, joints,
                                        reference=row == 2), (x, y))
                draw.text((x + 7, y + 5), label, fill="white", stroke_fill=INK, stroke_width=1, font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    strip.save(output)


def replay(record: Path, output: Path, ffmpeg: str, *, shared: bool = False,
           start_s: float | None = None, end_s: float | None = None,
           frame_times: list[float] | None = None) -> None:
    png = output.suffix.lower() == ".png"
    if not png and (output.suffix.lower() != ".mp4" or frame_times):
        raise ValueError("Use .mp4 for a video or .png for selected frames")
    if output.exists():
        raise FileExistsError(output)
    with np.load(record, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        steps = archive["steps"]
        qpos, target = archive["qpos"], archive["reference_qpos"]
        frames = archive["command_frames"]
        weights = archive["gate_weights"] if "gate_weights" in archive.files else None
    if meta["version"] != 1 or len(steps) < 2:
        raise ValueError("Unsupported rollout recording")
    if qpos.shape != target.shape or qpos.shape != (len(steps), 7 + len(meta["joint_names"])):
        raise ValueError("Rollout poses must match the recorded steps and joint names")

    hz = meta["control_hz"]
    seconds = steps / hz
    start = float(seconds[0]) if start_s is None else start_s
    end = float(seconds[-1]) if end_s is None else end_s
    if not np.isfinite([start, end]).all() or not seconds[0] <= start <= end <= seconds[-1]:
        raise ValueError(f"Select an interval within {seconds[0]:g}–{seconds[-1]:g} s")
    selection = np.flatnonzero((seconds >= start) & (seconds <= end))
    if len(selection) < (1 if png else 2):
        raise ValueError("The selected interval contains too few recorded samples")
    if png:
        requested = frame_times or [(start + end) / 2]
        if any(not np.isfinite(t) or not start <= t <= end for t in requested):
            raise ValueError(f"Select frame times within {start:g}–{end:g} s")
        indices = [int(selection[np.argmin(np.abs(seconds[selection] - t))]) for t in requested]
    else:
        indices = selection.tolist()

    model = make_model(shared)
    data = mujoco.MjData(model)
    joints = np.array([model.joint(name).qposadr[0] for name in meta["joint_names"]])
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 128, -18, 2.65
    camera.lookat[2] = 0.62
    if shared:
        ref_joints = np.array([model.joint(f"{REFERENCE_PREFIX}{name}").qposadr[0] for name in meta["joint_names"]])
        ref_base = int(model.joint(f"{REFERENCE_PREFIX}floating_base_joint").qposadr[0])
        _fit_shared_camera(camera, model, qpos[selection], target[selection])
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0

    ep, model_meta = meta["episode"], meta["model"]
    if "onnx" in model_meta:
        source = "Public" if model_meta["weights"] == "public" else "Local"
        model_label = f"{source} ONNX {Path(model_meta['onnx']).stem}"
    elif model_meta.get("architecture") == "causal_gencoord_nominal":
        encoder_label = "four-frame encoder" if model_meta["goal"] == "causal_motion_encoder" else "current goal"
        expert_label = "soft gate" if "recovery" in model_meta else "tracking expert"
        model_label = f"GenCoord {model_meta['iteration']:,} / {encoder_label} / {expert_label}"
    else:
        checkpoint = Path(model_meta["checkpoint"])
        model_label = f"Local {checkpoint.parent.name} / update {model_meta['iteration']:,}"
    radius = model_meta.get("recovery_command_radius_m")
    variant_label = None
    if radius is not None:
        variant_label = f"Recovery expert XY limit {radius:g} m"
    elif model_meta["weights"] == "local_checkpoint" and model_meta.get("initialization", False) is None:
        variant_label = "Trained from random initialization"
    if model_meta.get("neutral_recovery_arms"):
        variant_label = f"Arm reference attenuation / XY {radius:g} m" if radius is not None else "Arm reference attenuation"
    subtitle = f"{model_label}  /  {ep['clip']}  /  Trial {ep['trial']} of {meta['batch_size']} (zero-based)  /  MuJoCo G1"
    clip = ep["clip"]
    tracking_title = ("Walk reference tracking" if clip.startswith("walk") else
                      "Run reference tracking" if clip.startswith("run") else "Dance tracking")
    title = {"push": "Push-to-fall and recovery", "static": "Recovery from a fallen pose",
             "tracking": tracking_title}[meta["case"]]
    if meta["case"] == "push" and not ep["success"]:
        title = "Failed push-to-fall recovery"
    push = meta["push"]
    direction = None if push is None else np.array(ep["direction"], dtype=float)
    push_end = None if push is None else push["start_s"] + push["applied_duration_s"]
    force_label = None
    events = []
    if push is not None:
        axis = int(np.abs(direction).argmax())
        axis_label = ("+" if direction[axis] > 0 else "-") + "XYZ"[axis]
        force_label = f"{ep['force_newtons']:.1f} N {axis_label} world"
        events.append((push["start_s"], AMBER, f"Push {push['start_s']:.2f}–{push_end:.2f} s"))
    for key, label, color in (("fall_step", "Fell", RED), ("alignment_step", "XY realigned", TEAL),
                              ("standing_step", "Stood", BLUE), ("resumption_step", "Resumed", GREEN)):
        if ep[key] >= 0:
            time = ep[key] / hz
            events.append((time, color, f"{label} {time:.2f} s"))

    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    label_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    detail_font = ImageFont.truetype("DejaVuSans.ttf", 13)
    small_font = ImageFont.truetype("DejaVuSans.ttf", 12)
    timeline_start, timeline_end = (seconds[0], seconds[-1]) if png else (seconds[indices[0]], seconds[indices[-1]])
    timeline_span = timeline_end - timeline_start
    track_y = 472

    def timeline_x(time):
        fraction = np.clip((time - timeline_start) / timeline_span, 0.0, 1.0)
        return LEFT + (WIDTH - 2 * LEFT) * fraction

    def render_image(renderer, index):
        time, frame, pose, ref_pose = seconds[index], frames[index], qpos[index], target[index]
        active = push is not None and push["start_s"] <= time < push_end
        applied = direction if active else None
        image = Image.new("RGB", (WIDTH, HEIGHT), "#f6f8fa")
        if shared:
            view = _render_shared(renderer, model, data, camera, options, pose, ref_pose, joints,
                                  ref_joints, ref_base, applied)
            image.paste(view, (LEFT, TOP))
        else:
            image.paste(render_pose(renderer, model, data, camera, options, pose, joints, push=applied), (LEFT, TOP))
            image.paste(render_pose(renderer, model, data, camera, options, ref_pose, joints, reference=True), (RIGHT, TOP))

        draw = ImageDraw.Draw(image)
        draw.text((LEFT, 15), title, fill=INK, font=title_font)
        draw.text((LEFT, 47), subtitle, fill=MUTED, font=detail_font)
        draw.text((WIDTH - LEFT, 21), f"{time:05.2f} s", fill=INK, font=label_font, anchor="ra")
        if variant_label:
            badge_right = WIDTH - LEFT - 92
            badge_left = badge_right - draw.textlength(variant_label, font=label_font) - 20
            draw.rounded_rectangle((badge_left, 15, badge_right, 41), radius=5, fill="#e4eff5")
            draw.text((badge_left + 10, 20), variant_label, fill=BLUE, font=label_font)
        if shared:
            draw.text((LEFT, 77), "Simulated policy (white)", fill=INK, font=label_font)
            draw.text((LEFT + 244, 77), f"Advancing reference (blue)  /  Frame {frame:,}", fill=BLUE, font=label_font)
            heights = f"Pelvis height sim {pose[2]:.2f} m  /  ref {ref_pose[2]:.2f} m"
            draw.text((WIDTH - LEFT, 78), heights, fill=MUTED, font=detail_font, anchor="ra")
            view_label = "Fixed camera  /  Axes at recorded origin (0, 0)  /  Reference XY as recorded"
        else:
            draw.text((LEFT, 77), "Simulated policy", fill=INK, font=label_font)
            draw.text((RIGHT, 77), "Advancing motion reference", fill=BLUE, font=label_font)
            draw.text((LEFT + VIEW_WIDTH, 78), f"Pelvis {pose[2]:.2f} m", fill=MUTED, font=detail_font, anchor="ra")
            draw.text((RIGHT + VIEW_WIDTH, 78), f"Frame {frame:,}", fill=BLUE, font=detail_font, anchor="ra")
            view_label = "Matched viewpoints follow each pelvis"
        draw.text((LEFT, TOP + VIEW_HEIGHT + 6), view_label, fill=MUTED, font=small_font)
        xy_error = np.linalg.norm(pose[:2] - ref_pose[:2])
        draw.text((WIDTH - LEFT, TOP + VIEW_HEIGHT + 6), f"Pelvis XY distance {xy_error:.2f} m", fill=MUTED,
                  font=small_font, anchor="ra")
        if active:
            draw.rounded_rectangle((LEFT + 12, TOP + 12, LEFT + 176, TOP + 39), radius=4, fill="#fff1dc")
            draw.text((LEFT + 21, TOP + 18), force_label, fill=AMBER, font=label_font)

        draw.line((LEFT, track_y, WIDTH - LEFT, track_y), fill="#becad3", width=4)
        draw.line((LEFT, track_y, timeline_x(time), track_y), fill="#748ca2", width=4)
        if push is not None and push["start_s"] < timeline_end and push_end > timeline_start:
            draw.line((timeline_x(push["start_s"]), track_y, timeline_x(push_end), track_y), fill=AMBER, width=5)
        x = LEFT
        for event_time, color, caption in events:
            if timeline_start <= event_time <= timeline_end:
                event_x = timeline_x(event_time)
                draw.line((event_x, track_y - 6, event_x, track_y + 6), fill=color, width=2)
            draw.text((x, 491), caption, fill=color, font=label_font)
            x += draw.textlength(caption, font=label_font) + 21
        cursor = timeline_x(time)
        draw.ellipse((cursor - 3, track_y - 3, cursor + 3, track_y + 3), fill=INK)
        if weights is not None and int(steps[index]) < len(weights):
            nominal, recovery = weights[int(steps[index])]
            draw.text((LEFT, 513), f"Tracking {nominal:.0%}   Recovery {recovery:.0%}",
                      fill=MUTED, font=small_font)
        if meta["case"] != "tracking" and time >= seconds[-1] - 1:
            status = "Trial passed" if ep["success"] else "Recovery criteria unmet"
            draw.text((WIDTH - LEFT, 512), status, fill=GREEN if ep["success"] else RED, font=small_font, anchor="ra")
        return image

    output.parent.mkdir(parents=True, exist_ok=True)
    view_width = WIDTH - 2 * LEFT if shared else VIEW_WIDTH
    with mujoco.Renderer(model, height=VIEW_HEIGHT, width=view_width) as renderer:
        if png:
            strip = Image.new("RGB", (WIDTH, HEIGHT * len(indices)))
            for row, index in enumerate(indices):
                strip.paste(render_image(renderer, index), (0, row * HEIGHT))
            strip.save(output)
            return
        with TemporaryDirectory(dir=output.parent) as temporary:
            movie = Path(temporary) / "rollout.mp4"
            command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(hz / 2), "-i", "-", "-an",
                       "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", str(movie)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoding:
                for index in indices:
                    encoding.stdin.write(render_image(renderer, index).tobytes())
                encoding.stdin.close()
                if encoding.wait():
                    raise RuntimeError("Video encoding failed")
            movie.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Path to an FFmpeg executable")
    parser.add_argument("--shared-view", action="store_true", help="Show both poses in one fixed world view")
    parser.add_argument("--start-s", type=float, help="First recorded time to include")
    parser.add_argument("--end-s", type=float, help="Last recorded time to include")
    parser.add_argument("--keyframes", type=float, nargs="+", metavar="SEC",
                        help="Save selected times to a PNG. A PNG without times shows the interval midpoint.")
    args = parser.parse_args()
    if args.keyframes and not args.shared_view and args.start_s is None and args.end_s is None:
        keyframes(args.record, args.output, args.keyframes)
    else:
        replay(args.record, args.output, args.ffmpeg, shared=args.shared_view,
               start_s=args.start_s, end_s=args.end_s, frame_times=args.keyframes)
