"""Progress from late get-up poses toward the annotated ground poses."""

from __future__ import annotations

import hashlib
from math import cos, radians
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from stablemimic.motions import MotionBank


def resettable_pose(height: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Select non-upright poses with a margin from the training stand threshold."""
    return (height < 0.60) | (up < cos(radians(32)))


def _standing_anchor(upright: torch.Tensor, preferred_hold: int) -> int | None:
    padded = torch.nn.functional.pad(upright.to(torch.int8), (1, 1))
    changes = torch.diff(padded)
    starts = (changes == 1).nonzero().flatten()
    stops = (changes == -1).nonzero().flatten()
    if not starts.numel():
        return None
    lengths = stops - starts
    hold = min(preferred_hold, int(lengths.max()))
    return int(starts[(lengths >= hold).nonzero()[0, 0]])


class ReverseCurriculum:
    """Expand each clip from its pre-standing window using completed training recoveries."""

    def __init__(
        self,
        recovery: MotionBank,
        eligible: torch.Tensor,
        reference_standing: torch.Tensor,
        num_envs: int,
        *,
        stages: int = 4,
        initial_frames: int = 20,
        anchor_frames: int = 10,
        min_completed: int = 32,
        success_threshold: float = 0.70,
    ):
        if stages < 2 or min(initial_frames, anchor_frames, min_completed, num_envs) < 1:
            raise ValueError("Reverse curriculum needs at least two stages and positive sample counts")
        if not 0 < success_threshold <= 1:
            raise ValueError("Reverse curriculum success threshold must lie in (0, 1]")
        if eligible.shape != (len(recovery.states),) or reference_standing.shape != eligible.shape:
            raise ValueError("Reverse curriculum masks must cover every recovery reference frame")

        self._settings = (stages, initial_frames, anchor_frames, min_completed, success_threshold)
        self._min_completed = min_completed
        self._success_threshold = success_threshold
        self._frame_clip = recovery.clip_id
        self.device = recovery.states.device

        # Build the chronological bands once. Each live sampler uses device tensors.
        state = recovery.states.detach().cpu()
        upright = reference_standing.detach().cpu()
        up = 1 - 2 * state[:, 4:6].square().sum(dim=1)
        reset_frames = eligible.detach().cpu() & resettable_pose(state[:, 2], up) & ~upright
        frame_level = torch.full((len(state),), -1, dtype=torch.long)
        max_levels = []
        starts, ends, bottoms = (values.detach().cpu().tolist()
                                for values in (recovery.starts, recovery.ends, recovery.bottoms))
        for name, start, end, bottom in zip(recovery.names, starts, ends, bottoms, strict=True):
            if not 0 <= start <= bottom < end <= len(state):
                raise ValueError(f"Invalid recovery frame bounds in {name}")
            anchor = _standing_anchor(upright[bottom:end], anchor_frames)
            if anchor is None:
                raise ValueError(f"Reverse curriculum needs an upright reference segment in {name}")
            candidates = reset_frames[start:bottom + anchor].nonzero().flatten() + start
            ground = candidates[candidates <= bottom]
            higher = candidates[candidates > bottom]
            if not bool(reset_frames[bottom]) or not higher.numel():
                raise ValueError(f"Reverse curriculum needs the ground frame and a later get-up pose in {name}")

            frame_level[higher[-initial_frames:]] = 0
            earlier = higher[:-initial_frames].flip(0)
            intermediate_count = min(stages - 2, len(earlier))
            if intermediate_count:
                for level, frames in enumerate(earlier.tensor_split(intermediate_count), start=1):
                    frame_level[frames] = level
            else:
                ground = torch.cat((ground, earlier))
            max_level = intermediate_count + 1
            frame_level[ground] = max_level
            max_levels.append(max_level)

        if not max_levels:
            raise ValueError("Reverse curriculum needs recovery references")
        frame_bytes = frame_level.numpy().tobytes()
        clip_bytes = recovery.clip_id.detach().cpu().numpy().tobytes()
        self._layout = hashlib.sha256(frame_bytes + clip_bytes).hexdigest()
        self.frame_level = frame_level.to(self.device)
        self.max_level = torch.tensor(max_levels, device=self.device)
        self.level = torch.zeros_like(self.max_level)
        self._completed = torch.zeros_like(self.level)
        self._succeeded = torch.zeros_like(self.level)
        self._pending = torch.full((num_envs,), -1, device=self.device, dtype=torch.long)
        self._refresh_frames()

    def _refresh_frames(self) -> None:
        mask = (self.frame_level >= 0) & (self.frame_level <= self.level[self._frame_clip])
        self.available_frames = mask.nonzero().flatten()

    def sample(self, count: int, failure_count: torch.Tensor) -> torch.Tensor:
        """Draw the usual 50/50 uniform and failure-weighted mix from open frames."""
        frames = self.available_frames
        if count == 0:
            return frames[:0]
        uniform = frames[torch.randint(len(frames), (count,), device=self.device)]
        weights = failure_count[frames]
        weights = torch.where(weights.sum() > 0, weights, 1.0)
        hard = frames[torch.multinomial(weights, count, replacement=True)]
        return torch.where(torch.rand(count, device=self.device) < 0.5, hard, uniform)

    def _record(self, frames: torch.Tensor, finished: torch.Tensor, succeeded: torch.Tensor) -> None:
        indices = frames.clamp_min(0)
        clips = self._frame_clip[indices]
        frontier = finished & (frames >= 0) & (self.frame_level[indices] == self.level[clips])
        self._completed.index_add_(0, clips, frontier.long())
        self._succeeded.index_add_(0, clips, (frontier & succeeded).long())

    def begin(self, env_ids: torch.Tensor, frames: torch.Tensor, valid: torch.Tensor) -> None:
        """Track sampled recovery resets after noise. An interrupted attempt is discarded."""
        band = self.frame_level[frames]
        available = (band >= 0) & (band <= self.level[self._frame_clip[frames]])
        self._pending[env_ids] = torch.where(valid & available, frames, -1)

    def record(self, *, succeeded: torch.Tensor, failed: torch.Tensor) -> None:
        """Close attempts once when the task reports physical readiness or termination."""
        finished = succeeded | failed
        self._record(self._pending, finished, succeeded & ~failed)
        self._pending.masked_fill_(finished, -1)

    def advance(self) -> dict[str, float | int | None]:
        """Promote at most one band per clip from its latest completed frontier window."""
        checked = self._completed >= self._min_completed
        ratio_met = self._succeeded >= self._success_threshold * self._completed
        promoted = checked & ratio_met & (self.level < self.max_level)
        self.level.add_(promoted)
        attempts, successes, promotions, full_clips, total_level = torch.stack((
            (self._completed * checked).sum(),
            (self._succeeded * checked).sum(),
            promoted.sum(),
            (self.level == self.max_level).sum(),
            self.level.sum(),
        )).tolist()
        self._completed.masked_fill_(checked, 0)
        self._succeeded.masked_fill_(checked, 0)
        if promotions:
            self._refresh_frames()
        return {
            "reverse_curriculum_mean_stage": total_level / len(self.level),
            "reverse_curriculum_full_clips": full_clips,
            "reverse_curriculum_promotions": promotions,
            "reverse_curriculum_completed": attempts,
            "reverse_curriculum_success_rate": successes / attempts if attempts else None,
        }

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "layout": self._layout,
            "settings": self._settings,
            "level": self.level.detach().cpu().clone(),
            "completed": self._completed.detach().cpu().clone(),
            "succeeded": self._succeeded.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore completed outcomes. Resume starts with newly sampled physics states."""
        if (state.get("version"), state.get("layout"), state.get("settings")) != (1, self._layout, self._settings):
            raise ValueError("Checkpoint does not match the reverse curriculum reference bands and settings")
        level, completed, succeeded = (
            state[key].to(self.device) for key in ("level", "completed", "succeeded")
        )
        if any(field.shape != self.level.shape or field.dtype != torch.long
               for field in (level, completed, succeeded)):
            raise ValueError("Invalid reverse curriculum checkpoint tensor")
        if bool(((level < 0) | (level > self.max_level) | (succeeded < 0) | (completed < succeeded)).any()):
            raise ValueError("Invalid reverse curriculum checkpoint counters")
        self.level.copy_(level)
        self._completed.copy_(completed)
        self._succeeded.copy_(succeeded)
        self._pending.fill_(-1)
        self._refresh_frames()
