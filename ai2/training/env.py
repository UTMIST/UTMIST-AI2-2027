"""Gymnasium wrapper that turns the two-player game into a single-agent task against sampled opponents."""

from typing import Any

import gymnasium
import numpy as np

from ai2.agents import Agent
from ai2.game import CameraResolution, WarehouseBrawl
from ai2.training.opponents import OpponentsCfg
from ai2.training.rewards import RewardManager


class SelfPlayWarehouseBrawl(gymnasium.Env[np.ndarray, np.ndarray]):
    """Player 0 is the learner; player 1 is an opponent drawn from `opponent_cfg` on every reset.

    Rewards come from `reward_manager` when given, else from the game's built-in reward
    (progress toward the stage centre).
    """

    def __init__(
        self,
        reward_manager: RewardManager | None = None,
        opponent_cfg: OpponentsCfg | None = None,
        resolution: CameraResolution = CameraResolution.LOW,
    ) -> None:
        super().__init__()
        self._reward_manager = reward_manager
        self._opponent_cfg = opponent_cfg or OpponentsCfg()

        self._game = WarehouseBrawl(resolution=resolution)
        self.action_space = self._game.action_space
        self.act_helper = self._game.act_helper
        self.observation_space = self._game.observation_space
        self.obs_helper = self._game.obs_helper

        if reward_manager is not None:
            reward_manager.subscribe_signals(self._game)
        self._opponent: Agent | None = None
        self._opponent_obs: np.ndarray | None = None

    @property
    def game(self) -> WarehouseBrawl:
        return self._game

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._opponent is None or self._opponent_obs is None:
            raise RuntimeError("reset() must be called before step()")
        full_action = {0: action, 1: self._opponent.predict(self._opponent_obs)}
        observations, rewards, terminated, truncated, info = self._game.step(full_action)
        self._opponent_obs = observations[1]

        reward = rewards[0] if self._reward_manager is None else self._reward_manager.process(self._game)
        return self._as_declared(observations[0]), reward, terminated, truncated, info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        observations, info = self._game.reset()
        if self._reward_manager is not None:
            self._reward_manager.reset()
        self._opponent = self._opponent_cfg.sample(self)
        self._opponent.reset()
        self._opponent_obs = observations[1]
        return self._as_declared(observations[0]), info

    def _as_declared(self, obs: np.ndarray) -> np.ndarray:
        """The engine computes float64; the space declares float32, which is all an accelerator accepts.

        `DummyVecEnv` already stores float32, but `SubprocVecEnv` forwards what the env returns.
        """
        return obs.astype(self.observation_space.dtype, copy=False)

    def render(self) -> np.ndarray:  # type: ignore[override]
        return self._game.render()
