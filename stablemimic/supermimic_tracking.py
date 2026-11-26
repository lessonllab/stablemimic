"""Opt-in nominal-expert update via the upstream SuperMimic BPTT learner."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import nn

from stablemimic.supermimic_dynamics import GenCoordDynamics, JOINTS, STATE_DIM
from stablemimic.task import ACTION_CLIP, HISTORY, falling


class _DeploymentMean(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observations: TensorDict) -> torch.Tensor:
        return self.actor.routing(observations.select("actor", "gate"))[0]


class _TrackingWorldModelEnv:
    """Real replay seeds, with the deployed four-frame sensor history in imagination."""

    def __init__(self, model, actor, actor_inputs, fk, score, *, horizon, batch_size, minimum_tracking_weight):
        self.model = model
        self.actor = actor
        self.actor_inputs = actor_inputs
        self.fk = fk
        self.score = score
        self.dynamics = model.dynamics
        self.representation = model.representation
        self.horizon = horizon
        self.batch_size = batch_size
        self.minimum_tracking_weight = minimum_tracking_weight

    def set_replay(self, states, actions, references, context, valid_steps, seed):
        if actions.ndim != 3 or actions.shape[-1] != JOINTS:
            raise ValueError("Expected raw StableMimic actions[B,T,29]")
        batch, steps = actions.shape[:2]
        if states.shape != (batch, steps + 1, STATE_DIM) or references.shape != states.shape:
            raise ValueError("Expected physics states and aligned references with shape [B,T+1,71]")
        if context.shape != (batch, self.model.context_dim):
            raise ValueError("Expected matching context[B,C]")
        if steps < HISTORY + self.horizon:
            raise ValueError("Not enough transitions for both real history and imagined successors")
        device = self.model.device
        if valid_steps is None:
            valid = torch.ones((batch, steps), dtype=torch.bool, device=device)
        elif valid_steps.shape == (batch, steps) and valid_steps.dtype == torch.bool:
            valid = valid_steps.to(device)
        else:
            raise ValueError("Expected boolean valid_steps[B,T]")
        self.eligible = valid.unfold(1, HISTORY + self.horizon, 1).all(-1).nonzero()
        if not len(self.eligible):
            raise ValueError("No contiguous valid replay windows for tracking BPTT")
        self.states = states.detach().to(device=device, dtype=torch.float32)
        self.actions = actions.detach().to(device=device, dtype=torch.float32)
        self.references = references.detach().to(device=device, dtype=torch.float32)
        self.contexts = context.detach().to(device=device, dtype=torch.float32)
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.history_indices = torch.arange(1 - HISTORY, 1, device=device)
        self.future_indices = torch.arange(1, self.horizon + 1, device=device)
        self.valid_transitions = int(valid.sum())
        self.seed_candidates = 0
        self.nominal_candidates = 0

    def _encode_history(self, states, actions, targets) -> dict[str, torch.Tensor]:
        return {name: value.flatten(-2) for name, value in self.actor_inputs.next_frame(states, actions, targets).items()}

    def _tracking_weight(self, gate: torch.Tensor) -> torch.Tensor:
        return self.actor.preceding_logits(gate).softmax(dim=-1)[..., 0]

    @torch.no_grad()
    def sample_initial_states(self) -> TensorDict:
        draws = torch.randint(len(self.eligible), (4 * self.batch_size,), device=self.model.device, generator=self.rng)
        rows, start = self.eligible[draws].unbind(dim=-1)
        tick = start + HISTORY
        # History states k carry the action from k-1, including the oldest frame.
        past = tick[:, None] + self.history_indices
        history_states = self.states[rows[:, None], past]
        previous_actions = self.actions[rows[:, None], past - 1]
        history_targets = self.references[rows[:, None], past]
        history = self._encode_history(history_states, previous_actions, history_targets)
        nominal = self._tracking_weight(history["gate"])
        accepted = (nominal >= self.minimum_tracking_weight).float()
        count = int(accepted.sum())
        if not count:
            raise ValueError("Sampled seeds are outside the nominal gate region")
        self.seed_candidates += len(accepted)
        self.nominal_candidates += count
        chosen = torch.multinomial(accepted, self.batch_size, replacement=True, generator=self.rng)
        selected_rows = rows[chosen]
        final_tick = tick[chosen]
        targets = self.references[selected_rows[:, None], final_tick[:, None] + self.future_indices]
        return TensorDict(
            {"state": history_states[chosen, -1], "history_actor": history["actor"][chosen],
             "history_gate": history["gate"][chosen],
             "context": self.contexts[selected_rows], "targets": targets},
            batch_size=[self.batch_size],
        )

    def reset(self, start: TensorDict) -> TensorDict:
        self.state = start["state"]
        self.history = {"actor": start["history_actor"], "gate": start["history_gate"]}
        self.context = start["context"]
        self.targets = start["targets"]
        self.tick = 0
        self._surviving = torch.ones_like(self.state[:, 0], dtype=torch.bool)
        self.scored_steps = torch.zeros((), dtype=torch.long, device=self.state.device)
        return self.get_observations()

    def get_observations(self) -> TensorDict:
        return TensorDict({**self.history, "critic": self.state}, batch_size=[self.batch_size])

    def step(self, action: torch.Tensor):
        from stablemimic.imagined_actor import append_history

        applied = action.clamp(-ACTION_CLIP, ACTION_CLIP)
        target = self.targets[:, self.tick]
        self.state = self.model.predict(self.state, applied[:, None], self.context)[:, 0]
        reward = self.score(self.fk, self.state, target) * self.representation.dt
        self.history = append_history(self.history, self.actor_inputs.next_frame(self.state, applied, target))
        self.tick += 1
        with torch.no_grad():
            fell = falling(self.state[:, :3], 1 - 2 * self.state[:, 4:6].square().sum(-1))
            commanded_fall = falling(target[:, :3], 1 - 2 * target[:, 4:6].square().sum(-1))
            left_nominal = self._tracking_weight(self.history["gate"]) < self.minimum_tracking_weight
            terminate = (fell & ~commanded_fall) | left_nominal
            self.scored_steps = self.scored_steps + self._surviving.sum()
            self._surviving = self._surviving & ~terminate
        return self.get_observations(), reward, terminate.to(reward), {}


class TrackingBPTT:
    """Use a frozen fitted dynamics model to update only the GatedActor nominal expert."""

    def __init__(self, env, model: GenCoordDynamics, actor, *, horizon: int = 4, batch_size: int = 512,
                 learning_rate: float = 2e-4, discount: float = 0.99, minimum_tracking_weight: float = 0.8):
        from supermimic.learners.policy_learner import BpttPolicyLearner, BpttPolicyLearnerCfg

        from stablemimic.action_probe import tracking_fk, tracking_kernel
        from stablemimic.imagined_actor import ImaginedActorObservation, freeze_for_tracking

        if not (horizon > 0 and batch_size > 0 and learning_rate > 0 and 0 < discount <= 1):
            raise ValueError("Expected positive horizon, batch size, learning rate and discount")
        if not 0 <= minimum_tracking_weight <= 1:
            raise ValueError("minimum_tracking_weight must be between zero and one")
        if model.env is not env.unwrapped:
            raise ValueError("Use the simulation environment that supplied the model conventions")
        actor_inputs = ImaginedActorObservation.from_env(env)
        fk = tracking_fk(env)
        cfg = BpttPolicyLearnerCfg(
            horizon=horizon, batch_size=batch_size, lr=learning_rate, gamma=discount, noise=0.0,
        )
        freeze_for_tracking(actor)
        self.wm_env = _TrackingWorldModelEnv(
            model, actor, actor_inputs, fk, tracking_kernel, horizon=horizon, batch_size=batch_size,
            minimum_tracking_weight=minimum_tracking_weight,
        )
        self.learner = BpttPolicyLearner(_DeploymentMean(actor), self.wm_env, cfg, device=str(model.device))

    @classmethod
    def from_env(cls, env, model: GenCoordDynamics, actor, **kwargs) -> TrackingBPTT:
        return cls(env, model, actor, **kwargs)

    def update(self, states: torch.Tensor, actions: torch.Tensor, references: torch.Tensor, context: torch.Tensor, *,
               updates: int = 1, seed: int = 0, valid_steps: torch.Tensor | None = None) -> dict[str, float | int]:
        """Apply upstream BPTT from real seeds after validating the model on held-out physics.

        References share the physics state timestamps, joint order and XY
        alignment. The objective uses the six tracking terms, matching the
        tracking-only PPO comparison.
        """
        if updates < 1:
            raise ValueError("Expected at least one BPTT update")
        self.wm_env.set_replay(states, actions, references, context, valid_steps, seed)
        scored = 0
        for _ in range(updates):
            stats = self.learner.update()
            scored += int(self.wm_env.scored_steps)
        sampled = updates * self.wm_env.batch_size
        return {name: float(value) for name, value in stats.items()} | {
            "rounds": updates,
            "imagined_steps": sampled * self.wm_env.horizon,
            "scored_imagined_steps": scored,
            "sampled_real_seeds": sampled,
            "eligible_real_windows": len(self.wm_env.eligible),
            "valid_real_transitions": self.wm_env.valid_transitions,
            "real_seed_candidates": self.wm_env.seed_candidates,
            "nominal_seed_candidates": self.wm_env.nominal_candidates,
        }

