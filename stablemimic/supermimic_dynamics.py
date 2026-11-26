"""Official SuperMimic GenCoord model for recorded StableMimic simulator transitions."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from tensordict import TensorDict

from stablemimic.task import ACTION_CLIP, POLICY_JOINTS


JOINTS = len(POLICY_JOINTS)
STATE_DIM = 13 + 2 * JOINTS
# [[p_link, q_wxyz], q_native, [v_link_world, omega_link_world], dq_native].
STATE_LAYOUT = (("root_link_pos_local", 3), ("root_link_quat_w", 4), ("joint_pos", JOINTS),
                ("root_link_lin_vel_w", 3), ("root_link_ang_vel_w", 3), ("joint_vel", JOINTS))
CONTEXT_EVENTS = ("foot_friction", "base_com", "encoder_bias")


def _shared_action_parameter(value, n_envs: int, device: torch.device) -> torch.Tensor:
    values = torch.as_tensor(value, device=device, dtype=torch.float32).broadcast_to((n_envs, JOINTS))
    if not torch.equal(values, values[:1].expand_as(values)):
        raise ValueError("GenCoord requires the same action affine parameters in each environment")
    return values[0].clone()


class GenCoordDynamics:
    """Fit official SuperMimic dynamics on real physics without updating an actor.

    States use STATE_LAYOUT and joint names in mjlab articulation order. The action
    arguments of fit/predict/joint_targets are raw StableMimic actions in policy order.
    Read context for the same reset/physics as each recorded rollout. For a fixed
    nominal environment context has zero columns.
    """

    def __init__(self, env, *, horizon: int = 8, batch_size: int = 2048, num_batches: int = 10,
                 hidden_dims: tuple[int, ...] = (2048, 2048, 2048), learning_rate: float = 2e-4):
        from mjlab.envs.mdp.actions import JointPositionAction

        from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
        from supermimic.models import Dynamics
        from supermimic.representations import create_representation
        from supermimic.sim_context import SimContext

        if min(horizon, batch_size, num_batches) < 1:
            raise ValueError("horizon, batch_size and num_batches must be positive")
        self.env = env.unwrapped
        self.device = torch.device(self.env.device)
        self.robot = self.env.scene["robot"]
        self.joint_names = tuple(self.robot.joint_names)
        if set(self.joint_names) != set(POLICY_JOINTS) or len(self.joint_names) != JOINTS:
            raise ValueError("GenCoord requires the named StableMimic G1 joints")
        self.to_native = torch.tensor([POLICY_JOINTS.index(name) for name in self.joint_names], device=self.device)
        terms = self.env.action_manager.active_terms
        if len(terms) != 1:
            raise ValueError("GenCoord requires one joint position action term")
        term = self.env.action_manager.get_term(terms[0])
        if (not isinstance(term, JointPositionAction) or tuple(term.target_names) != self.joint_names
                or term.cfg.clip is not None):
            raise ValueError("GenCoord requires an affine joint position term in native G1 order")
        scale = _shared_action_parameter(term.scale, self.env.num_envs, self.device)
        offset = _shared_action_parameter(term.offset, self.env.num_envs, self.device)
        self.sim_context = (SimContext.from_env(self.env)
                            if any(name in self.env.cfg.events for name in CONTEXT_EVENTS) else None)
        self.context_dim = self.sim_context.output_dim if self.sim_context is not None else 0
        self.action_clip = ACTION_CLIP if "stable_motion" in self.env.cfg.commands else None
        self._bias_columns = self.sim_context.find("encoder_bias") if self.sim_context is not None else None
        if self._bias_columns is None and torch.count_nonzero(self.robot.data.encoder_bias):
            raise ValueError("A nonzero encoder bias requires encoder_bias in the simulation context")
        self.representation = create_representation(
            "gencoord", STATE_DIM, JOINTS, self.env.step_dt, self.env.cfg.decimation,
            self.robot.data.default_joint_pos[0].clone(), actor_obs_mode="rep_state",
        ).to(self.device)
        self.dynamics = Dynamics(
            self.representation, JOINTS, self.context_dim, scale, offset, hidden_dims=hidden_dims,
        ).to(self.device)
        # Upstream counts state samples. A window of horizon transitions has horizon + 1 states.
        cfg = WorldModelLearnerCfg(
            lr=learning_rate, batch_size=batch_size, num_batches=num_batches, horizon=horizon + 1,
        )
        self.learner = WorldModelLearner(self.dynamics, self.representation, cfg, device=str(self.device))
        if self.device.type == "cpu":
            # Use the same upstream operations eagerly for small CPU audits.
            self.learner._compiled_represent = self.representation.represent
            self.learner._compiled_rollout = self.learner._rollout
            self.learner._compiled_compute_losses = self.learner._compute_losses
        self.dynamics.eval().requires_grad_(False)
        self.config = dict(horizon=horizon, batch_size=batch_size, num_batches=num_batches,
                           hidden_dims=tuple(hidden_dims), learning_rate=learning_rate)
        self._fit_config = asdict(cfg)

    @classmethod
    def from_env(cls, env, **kwargs) -> GenCoordDynamics:
        return cls(env, **kwargs)

    @torch.no_grad()
    def read_state(self) -> torch.Tensor:
        """Snapshot the current real state in (B,71) with an env-local position."""
        d = self.robot.data
        return torch.cat((d.root_link_pos_w - self.env.scene.env_origins, d.root_link_quat_w, d.joint_pos,
                          d.root_link_lin_vel_w, d.root_link_ang_vel_w, d.joint_vel), dim=-1)

    @torch.no_grad()
    def read_context(self) -> torch.Tensor:
        """Snapshot the normalized fixed model context of the simulation (B,C)."""
        if self.sim_context is None:
            return self.dynamics.action_scale.new_empty((self.env.num_envs, 0))
        return self.sim_context.read(self.env)

    def _native_actions(self, actions: torch.Tensor) -> torch.Tensor:
        native = actions.to(self.dynamics.action_scale).index_select(-1, self.to_native)
        return native if self.action_clip is None else native.clamp(-self.action_clip, self.action_clip)

    def joint_targets(self, actions: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Physical requested joint angles [B,...,29] in mjlab order, before actuator torque limits."""
        if actions.ndim < 2 or actions.shape[-1] != JOINTS or context.shape != (len(actions), self.context_dim):
            raise ValueError("Expected actions[B,...,29] and matching context[B,C]")
        targets = self.dynamics.proc(self._native_actions(actions))
        if self._bias_columns is None:
            return targets
        bias = self.sim_context.denormalize(context.to(targets), self._bias_columns)
        return targets - bias.reshape(len(actions), *((1,) * (actions.ndim - 2)), JOINTS)

    def _check_rollout(self, state: torch.Tensor, actions: torch.Tensor, context: torch.Tensor) -> None:
        if actions.ndim != 3 or actions.shape[-1] != JOINTS or not actions.shape[0] or not actions.shape[1]:
            raise ValueError("Expected a nonempty actions[B,T,29] tensor")
        if state.shape != (len(actions), STATE_DIM) or context.shape != (len(actions), self.context_dim):
            raise ValueError("Expected matching state[B,71] and context[B,C] tensors")

    def predict(self, state: torch.Tensor, actions: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Predict successor states [B,T,71]. Gradients flow through all supplied actions."""
        self._check_rollout(state, actions, context)
        state = state.to(self.dynamics.action_scale)
        context = context.to(state)
        # Rollout collectors often record under inference_mode and audit the
        # same states later with action autograd enabled.
        if torch.is_inference(state):
            state = state.clone()
        if torch.is_inference(context):
            context = context.clone()
        aux = self.representation.extract_aux_state(state)
        rep = self.representation.represent(state)
        successors = []
        for action in self._native_actions(actions).unbind(dim=1):
            aux, rep = self.dynamics(rep, action, aux, context)
            successors.append(self.representation.reconstruct_full_state(aux, rep))
        return torch.stack(successors, dim=1)

    def fit(self, states: torch.Tensor, actions: torch.Tensor, context: torch.Tensor, *,
            updates: int = 1, seed: int = 0, valid_steps: torch.Tensor | None = None,
            update_normalization: bool = True) -> dict[str, float]:
        """Train from real sequences, using state t/action t to predict state t+1.

        Input states have shape [B,T+1,71], actions [B,T,29], and one constant
        context [B,C] per row. Set valid_steps[B,T] false at a reset or unmodeled
        disturbance. Sampled windows only contain contiguous valid transitions.
        Keep validation and repeated training sets out of fresh normalizer updates.
        """
        if states.ndim != 3 or not states.shape[1]:
            raise ValueError("Expected states[B,T+1,71]")
        self._check_rollout(states[:, 0], actions, context)
        if states.shape[1] != actions.shape[1] + 1 or updates < 1:
            raise ValueError("Expected T+1 states for T actions and at least one update")
        horizon = self.config["horizon"]
        if actions.shape[1] < horizon:
            raise ValueError(f"Need at least {horizon} transitions per row")
        if valid_steps is not None and (valid_steps.shape != actions.shape[:2] or valid_steps.dtype != torch.bool):
            raise ValueError("Expected boolean valid_steps[B,T]")
        # Inputs may be snapshots created inside inference_mode during data collection.
        # Indexing/model optimization here use new autograd-safe tensors.
        states = states.detach().to(self.dynamics.action_scale)
        context = context.detach().to(states)
        native = self._native_actions(actions.detach())
        valid = (torch.ones(actions.shape[:2], dtype=torch.bool, device=self.device)
                 if valid_steps is None else valid_steps.to(self.device))
        eligible = valid.unfold(1, horizon, 1).all(-1).nonzero()
        if not len(eligible):
            raise ValueError("No contiguous valid replay windows")
        if not torch.isfinite(context).all():
            raise ValueError("Non-finite simulation context")
        current, successor, new_actions = states[:, :-1][valid], states[:, 1:][valid], native[valid]
        if not all(torch.isfinite(value).all() for value in (current, successor, new_actions)):
            raise ValueError("A valid replay transition contains non-finite physics data")
        if update_normalization:
            with torch.no_grad():
                self.learner.update_normalization(current, new_actions)
        del current, successor, new_actions
        rng = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.arange(horizon + 1, device=self.device)
        batch_size = self.config["batch_size"]

        def draw_batch() -> TensorDict:
            draws = torch.randint(len(eligible), (batch_size,), generator=rng, device=self.device)
            row, start = eligible[draws].unbind(dim=-1)
            frame_ids = start[:, None] + timesteps
            chosen = native[row[:, None], frame_ids[:, :-1]]
            # Upstream learner's last action is unused. Every supplied real action gets a successor.
            padded = torch.cat((chosen, torch.zeros_like(chosen[:, :1])), dim=1)
            return TensorDict(
                {"state": states[row[:, None], frame_ids], "action": padded,
                 "sim_ctx": context[row, None].expand(-1, horizon + 1, -1)},
                batch_size=(batch_size, horizon + 1),
            )

        try:
            for _ in range(updates):
                stats = self.learner.update(draw_batch() for _ in range(self.config["num_batches"]))
        finally:
            self.dynamics.eval().requires_grad_(False)
        return {key: float(value) for key, value in stats.items()}

    def _layout(self) -> dict:
        return {
            "state": STATE_LAYOUT, "native_joints": self.joint_names, "policy_joints": POLICY_JOINTS,
            "context": (() if self.sim_context is None
                        else tuple((spec.name, spec.dim) for spec in self.sim_context.specs)),
            "action_clip": self.action_clip, "step_dt": self.env.step_dt, "decimation": self.env.cfg.decimation,
        }

    def save(self, path: Path | str) -> None:
        """Save dynamics, its fitted normalizers, the context layout, and the upstream optimizer."""
        torch.save(
            {"format": 1, "layout": self._layout(), "config": self.config, "learner_config": self._fit_config,
             "dynamics": self.dynamics.state_dict(),
             "context": None if self.sim_context is None else self.sim_context.state_dict(),
             "optimizers": [optimizer.state_dict() for optimizer in self.learner.optimizers]},
            path,
        )

    @classmethod
    def from_checkpoint(cls, env, path: Path | str) -> GenCoordDynamics:
        """Restore into an environment with the same state/action/time/context conventions."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["format"] != 1:
            raise ValueError("Unrecognized GenCoord checkpoint format")
        model = cls.from_env(env, **payload["config"])
        if model._layout() != payload["layout"] or model._fit_config != payload["learner_config"]:
            raise ValueError("The checkpoint uses incompatible GenCoord state/action/time/context settings")
        for name in ("action_scale", "action_offset"):
            if not torch.equal(getattr(model.dynamics, name).cpu(), payload["dynamics"][name]):
                raise ValueError(f"The checkpoint uses different physical {name} values")
        if model.sim_context is not None:
            for key, value in model.sim_context.state_dict().items():
                if not torch.equal(value.cpu(), payload["context"][key]):
                    raise ValueError(f"The checkpoint uses different simulation context {key} values")
        model.dynamics.load_state_dict(payload["dynamics"])
        for optimizer, state in zip(model.learner.optimizers, payload["optimizers"], strict=True):
            # load_state_dict won't transfer per-group tensor hyperparameters.
            for group in state["param_groups"]:
                if torch.is_tensor(group["lr"]):
                    group["lr"] = group["lr"].to(model.device)
            optimizer.load_state_dict(state)
        return model

