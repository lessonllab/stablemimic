"""Use an MBRL-trained nominal expert with the existing StableMimic sensor interface."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from stablemimic.causal_state import CausalState
from stablemimic.causal_teacher import repeat_current_goal
from stablemimic.policy import ACTOR_FRAME, ACTOR_SIZE, GATE_SIZE, HISTORY, Mixture, _recovery_latent


class CausalTrackingExpert(nn.Module):
    """Run the frozen native feedback decoder using only current/past raw command and sensors."""

    def __init__(self, bridge, native, action_order, *, encoder=None, fixed_height=None):
        super().__init__()
        self.bridge = bridge
        self.observation_norm = native.obs_normalizer
        self.decoder = native.decoder
        self.native_goal_norm = native.goal_normalizers["motion"] if encoder is None else None
        self.motion_encoder = native.encoders["motion"] if encoder is None else encoder
        self.pelvis_feedback = getattr(native, "pelvis_feedback", None)
        self.fixed_height = fixed_height
        self.register_buffer("output_order", action_order.detach().clone())

    def forward(self, policy, gate):
        height = None if self.fixed_height is None else torch.full_like(policy[..., :1], self.fixed_height)
        current = self.bridge(policy, gate, root_height=height)
        if self.native_goal_norm is None:
            frame = policy.unflatten(-1, (HISTORY, ACTOR_FRAME))
            order = self.bridge.to_native
            q_history = frame[..., :29].index_select(-1, order)
            dq_history = frame[..., 29:58].index_select(-1, order)
            latent = self.motion_encoder(q_history, dq_history, current.reference_root_rot6d)
        else:
            goal = self.native_goal_norm(repeat_current_goal(current.current_goal))
            latent = torch.tanh(self.motion_encoder(goal))
        state = self.observation_norm(current.rep_state)
        action = self.decoder(torch.cat((latent, state), dim=-1))
        if self.pelvis_feedback is not None:
            action = action + self.pelvis_feedback(self.bridge.relative_pelvis_position(policy, gate))
        return action.index_select(-1, self.output_order)


class CausalPolicy(nn.Module):
    def __init__(self, tracker: CausalTrackingExpert, recovery=None):
        super().__init__()
        self.tracker = tracker
        self.normalizer = None if recovery is None else recovery.obs_normalizer
        if recovery is not None:
            self.recovery = recovery.mlp.experts[1]
            self.gate = recovery.mlp.gate
            self.radius = recovery.recovery_command_radius
            self.register_buffer("neutral_arm_pose", recovery._recovery_nominal_joint_positions)

    def forward(self, policy, gate):
        tracking_action = self.tracker(policy, gate)
        if self.normalizer is None:
            weight = torch.ones_like(tracking_action[..., :1])
            return tracking_action, torch.cat((weight, torch.zeros_like(weight)), dim=-1)
        latent = self.normalizer(torch.cat((policy, gate), dim=-1))
        latent = _recovery_latent(latent, policy, self.normalizer, self.radius, self.neutral_arm_pose)
        recovery_action = self.recovery(latent[..., -(ACTOR_SIZE + GATE_SIZE):-GATE_SIZE])
        return Mixture.blend(tracking_action, recovery_action, self.gate(latent[..., -GATE_SIZE:]))

    def routing(self, observations):
        return self(observations["actor"], observations["gate"])


def build_policy(env, observations, args):
    from stablemimic.cli import _actor, _load_actor
    from stablemimic.native_teacher import NativeTeacher

    native = NativeTeacher.from_checkpoint(env, args.causal_native, config=args.teacher_config)
    component = None
    provenance = {"architecture": "causal_gencoord_nominal", "weights": "causal_native",
                  "native_source": native.provenance,
                  "checkpoint": native.provenance["checkpoint"],
                  "iteration": native.provenance.get("iteration", native.provenance.get("saved_step", 0)),
                  "goal": "current_repeated", "root_height": "foot_geometry"}
    height = native.provenance.get("actor_fixed_root_height")
    if height is not None:
        provenance["root_height"] = {"constant_m": height}
    if "pelvis_feedback" in native.provenance:
        provenance["pelvis_feedback"] = native.provenance["pelvis_feedback"]
    if args.causal_encoder:
        from stablemimic.latent_distill import load_encoder

        component, metadata = load_encoder(args.causal_encoder, native.provenance["sha256"], env.device)
        provenance.update(goal="causal_motion_encoder", motion_encoder=metadata)
    recovery = None
    if args.recovery_checkpoint:
        recovery = _actor(observations, env.device).eval()
        saved = _load_actor(recovery, args.recovery_checkpoint)
        recovery.set_recovery_command_radius(args.recovery_command_radius)
        recovery.set_neutral_recovery_arms(args.neutral_recovery_arms)
        provenance.update(recovery={"checkpoint": str(Path(args.recovery_checkpoint).resolve()),
                                    "sha256": hashlib.sha256(args.recovery_checkpoint.read_bytes()).hexdigest(),
                                    "iteration": saved["iteration"], "initialization": saved["initialization"]},
                          recovery_command_radius_m=args.recovery_command_radius,
                          neutral_recovery_arms=args.neutral_recovery_arms)
    elif args.recovery_command_radius is not None or args.neutral_recovery_arms:
        raise ValueError("Recovery settings require a recovery checkpoint")
    tracker = CausalTrackingExpert(CausalState.from_env(env), native.actor, native._task.to_policy,
                                   encoder=component, fixed_height=height)
    return CausalPolicy(tracker, recovery).eval().requires_grad_(False), provenance
