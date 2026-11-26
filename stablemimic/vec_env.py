"""StableMimic transition flags for the PPO rollout buffer."""

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper


class StableMimicVecEnvWrapper(RslRlVecEnvWrapper):
    def __init__(self, env: ManagerBasedRlEnv, clip_actions: float | None = None,
                 *, mask_terminal_timeouts: bool = False):
        super().__init__(env, clip_actions)
        self.mask_terminal_timeouts = mask_terminal_timeouts

    def step(self, actions):
        observations, rewards, dones, extras = super().step(actions)
        if self.mask_terminal_timeouts and "time_outs" in extras:
            extras["time_outs"] = extras["time_outs"] & ~self.unwrapped.reset_terminated
        return observations, rewards, dones, extras
