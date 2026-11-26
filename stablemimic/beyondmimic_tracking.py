"""BeyondMimic's G1 tracking terminations and failure-time sampling.

Upstream recipe: HybridRobotics/whole_body_tracking, tracking_env_cfg.py and
mdp/{terminations,commands}.py. The multi-clip sampler keeps StableMimic's
clip mixture, reset support, and episode horizon. Failures past the last
eligible start contribute to the last bin of that clip.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from stablemimic.task import FPS, StableReference, StableReferenceCfg


END_EFFECTORS = ("left_ankle_roll_link", "right_ankle_roll_link",
                 "left_wrist_yaw_link", "right_wrist_yaw_link")
HEIGHT_THRESHOLD_M = 0.25
GRAVITY_Z_THRESHOLD = 0.8
EXPLORATION = 0.1
EMA_RATE = 0.001


def termination_terms(pos: torch.Tensor, quat: torch.Tensor, target_pos: torch.Tensor,
                      target_quat: torch.Tensor, gravity_w: torch.Tensor, torso: int,
                      end_effectors: torch.Tensor) -> torch.Tensor:
    """Return [anchor height, anchor orientation, end-effector height] by environment."""
    z_error = (pos[..., 2] - target_pos[..., 2]).abs()
    anchor_height = z_error[:, torso] > HEIGHT_THRESHOLD_M
    ref_gravity_z = quat_apply_inverse(target_quat[:, torso], gravity_w)[:, 2]
    robot_gravity_z = quat_apply_inverse(quat[:, torso], gravity_w)[:, 2]
    anchor_orientation = (ref_gravity_z - robot_gravity_z).abs() > GRAVITY_Z_THRESHOLD
    # The upstream relative-body transform adopts the reference anchor height
    # and rotates only in yaw, so it leaves the reference body heights intact.
    effector_height = (z_error[:, end_effectors] > HEIGHT_THRESHOLD_M).any(dim=1)
    return torch.stack((anchor_height, anchor_orientation, effector_height), dim=1)


class FailureTimeSampler:
    """Independent half-open ~1 s bins over the legal start offsets of each clip."""

    def __init__(self, spans: torch.Tensor):
        self.spans = spans
        self.bin_count = spans // FPS + 1
        self.bin_ids = torch.arange(int(self.bin_count.max()), device=spans.device)
        self.valid = self.bin_ids[None, :] < self.bin_count[:, None]
        self.ema = torch.zeros_like(self.valid, dtype=torch.float32)
        self.pending = torch.zeros_like(self.ema)
        self.failures = torch.zeros(4, dtype=torch.long, device=spans.device)

    def record(self, clip: torch.Tensor, offset: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        failed = labels.any(dim=1)
        bins = self.bin_count[clip]
        index = (offset * bins // self.spans[clip]).clamp_min(0).minimum(bins - 1)
        self.pending.flatten().scatter_add_(0, clip * self.ema.shape[1] + index, failed.float())
        self.failures[0] += failed.sum()
        self.failures[1:] += labels.sum(dim=0)
        return failed

    def advance(self) -> None:
        # The upstream default has a one-bin kernel. The reset on this tick
        # uses the previous EMA, then the new terminal labels are folded in.
        self.ema.mul_(1.0 - EMA_RATE).add_(self.pending, alpha=EMA_RATE)
        self.pending.zero_()

    def weights(self) -> torch.Tensor:
        return self.ema + self.valid * (EXPLORATION / self.bin_count[:, None])

    def sample(self, clip: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
        unit = torch.rand(len(clip), device=clip.device)
        weights = self.weights()[clip]
        cumulative = weights.cumsum(dim=1)
        target = unit * cumulative[:, -1]
        bins = self.bin_count[clip]
        index = (cumulative <= target[:, None]).sum(dim=1).minimum(bins - 1)
        chosen = weights.gather(1, index[:, None])[:, 0]
        before = cumulative.gather(1, index[:, None])[:, 0] - chosen
        within = ((target - before) / chosen).clamp(0.0, 1.0)
        lo = (index * span + bins - 1) // bins
        hi = ((index + 1) * span + bins - 1) // bins
        sampled = (lo + (within * (hi - lo)).long()).minimum(hi - 1)
        # Preserve the original uniform reset draw while this clip has no
        # observed failures, including the common first reset at the same seed.
        return torch.where(self.ema[clip].any(dim=1), sampled, (unit * span).long())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name).detach().cpu() for name in ("ema", "failures")}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        for name, tensor in self.state_dict().items():
            saved = state[name]
            if saved.shape != tensor.shape or saved.dtype != tensor.dtype:
                raise ValueError("BeyondMimic sampling state does not match the current clips")
            if not torch.isfinite(saved).all() or (saved < 0).any():
                raise ValueError("Invalid BeyondMimic failure counts")
            getattr(self, name).copy_(saved)

    def metrics(self) -> dict[str, int]:
        labels = ("failures", "anchor_height", "anchor_orientation", "end_effector_height")
        return {f"beyondmimic_{name}_total": value for name, value in zip(labels, self.failures.tolist(), strict=True)}


class BeyondMimicReferenceCfg(StableReferenceCfg):
    def build(self, env) -> BeyondMimicReference:
        return BeyondMimicReference(self, env)


class BeyondMimicReference(StableReference):
    def __init__(self, cfg: BeyondMimicReferenceCfg, env):
        if not (cfg.matched_tracking and cfg.sampling_groups and cfg.variant == "paper"):
            raise ValueError("BeyondMimic requires grouped matched tracking and the paper reward")
        super().__init__(cfg, env)
        lengths = self.tracking.ends - self.tracking.starts
        spans = ((lengths * cfg.tracking_sample_fraction).long() - env.max_episode_length - 1).clamp_min(1)
        self.failure_sampler = FailureTimeSampler(spans)
        self.end_effectors = torch.tensor([cfg.body_names.index(name) for name in END_EFFECTORS], device=self.device)

    def _tracking_reset_offset(self, clip, span):
        return self.failure_sampler.sample(clip, span)

    def _matched_tracking_failure(self, fell, pos, quat, target_pos, target_quat, origins):
        labels = termination_terms(pos, quat, target_pos + origins[:, None, :], target_quat,
                                   self.robot.data.gravity_vec_w, self.torso, self.end_effectors)
        return self.failure_sampler.record(self.tracking.clip_id[self.track_frame],
                                           self.track_frame - self.track_start, labels)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        super()._update_command(env_ids)
        if env_ids is None:
            self.failure_sampler.advance()
