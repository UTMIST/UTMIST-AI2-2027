"""Agents backed by Stable-Baselines3 / sb3-contrib models."""

import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import VecEnv
from torch import nn
from torch.nn import functional

from ai2.agents.lean_policy import LeanActor
from ai2.agents.trainable import TrainableAgent
from ai2.game import FPS

SB3_DEFAULTS: dict[str, Any] = {
    "verbose": 0,
    "n_steps": FPS * 90 * 3,
    "batch_size": 128,
    "ent_coef": 0.01,
}
RECURRENT_PPO_DEFAULTS: dict[str, Any] = {
    "verbose": 0,
    "n_steps": FPS * 90 * 20,
    "batch_size": 16,
    "ent_coef": 0.05,
    "policy_kwargs": {
        "activation_fn": nn.ReLU,
        "lstm_hidden_size": 512,
        "net_arch": {"pi": [32, 32], "vf": [32, 32]},
        "shared_lstm": True,
        "enable_critic_lstm": False,
        "share_features_extractor": True,
    },
}


def steps_per_env(rollout_steps: int, num_envs: int) -> int:
    """Split a rollout of `rollout_steps` over `num_envs` environments, at least one step each."""
    steps = rollout_steps // num_envs
    if steps < 1:
        raise ValueError(f"n_steps={rollout_steps} is fewer than one step for each of {num_envs} envs")
    return steps


class SB3Agent(TrainableAgent):
    """Any Stable-Baselines3 algorithm (PPO by default); `model_kwargs` override `SB3_DEFAULTS`.

    `n_steps` is the rollout length of a whole update, shared by all training envs (SB3's own `n_steps`
    is per env), so raising `num_envs` makes collection faster without making updates bigger. Each
    env then runs `n_steps // num_envs` steps and `batch_size` stays the minibatch size of the update.

    A `policy_kwargs` entry in `model_kwargs` also wins over whatever policy arguments a checkpoint
    stored, so networks defined in a submission file load without importing the training module.
    """

    def __init__(
        self,
        sb3_class: type[BaseAlgorithm] = PPO,
        file_path: str | Path | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        *,
        fresh: bool = False,
    ) -> None:
        super().__init__(file_path, fresh=fresh)
        self._sb3_class = sb3_class
        self._model_kwargs = {**self._defaults, **(model_kwargs or {})}
        self._policy_override = (model_kwargs or {}).get("policy_kwargs")
        self._actor_model: BaseAlgorithm | None = None
        self._actor: LeanActor | None = None

    _defaults: Mapping[str, Any] = SB3_DEFAULTS
    _policy = "MlpPolicy"

    def predict(self, obs: np.ndarray) -> np.ndarray:
        actor = self._lean_actor()
        if actor is not None:
            return actor.act(obs)
        action, _ = self.model.predict(obs)
        return action

    def _lean_actor(self) -> LeanActor | None:
        """The faster equivalent of `model.predict` where there is one; rebuilt when the model is replaced."""
        model = self.model
        if model is not self._actor_model:
            policy = model.policy
            self._actor = LeanActor.for_policy(policy) if isinstance(policy, ActorCriticPolicy) else None
            self._actor_model = model
        return self._actor

    def _new_model(self, env: gymnasium.Env[Any, Any]) -> BaseAlgorithm:
        return self._sb3_class(self._policy, env, device=self.device, **self._model_kwargs)

    def _load_model(self, source: Path | io.BufferedIOBase, env: VecEnv | None = None) -> BaseAlgorithm:
        overrides = {} if self._policy_override is None else {"policy_kwargs": self._policy_override}
        return self._sb3_class.load(
            source, env=env, device=self.device, custom_objects=overrides, **self._rollout_kwargs(env)
        )

    def _rollout_kwargs(self, env: VecEnv | None) -> dict[str, Any]:
        if env is None or "n_steps" not in self._model_kwargs:
            return {}
        per_env = steps_per_env(self._model_kwargs["n_steps"], env.num_envs)
        if self._model_kwargs.get("batch_size", 0) > per_env * env.num_envs:
            raise ValueError(f"batch_size is larger than the rollout of {per_env * env.num_envs} steps")
        return {"n_steps": per_env}


class MLPPolicy(nn.Module):
    """obs -> Linear -> ReLU -> Linear -> ReLU -> Linear, all `hidden_dim` wide."""

    def __init__(self, obs_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim, dtype=torch.float32)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = functional.relu(self.fc1(obs))
        x = functional.relu(self.fc2(x))
        return self.fc3(x)


class MLPExtractor(BaseFeaturesExtractor):
    """SB3 features extractor wrapping `MLPPolicy`."""

    def __init__(
        self, observation_space: gymnasium.spaces.Box, features_dim: int = 64, hidden_dim: int = 64
    ) -> None:
        super().__init__(observation_space, features_dim)
        self.model = MLPPolicy(obs_dim=observation_space.shape[0], hidden_dim=hidden_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model(obs)


class CustomAgent(SB3Agent):
    """`SB3Agent` whose policy uses the given features extractor, for new and loaded models alike."""

    def __init__(
        self,
        sb3_class: type[BaseAlgorithm] = PPO,
        file_path: str | Path | None = None,
        *,
        extractor: type[BaseFeaturesExtractor],
        extractor_kwargs: Mapping[str, Any] | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        fresh: bool = False,
    ) -> None:
        policy_kwargs = {
            "features_extractor_class": extractor,
            "features_extractor_kwargs": dict(extractor_kwargs or {}),
            **(model_kwargs or {}).get("policy_kwargs", {}),
        }
        super().__init__(
            sb3_class, file_path, {**(model_kwargs or {}), "policy_kwargs": policy_kwargs}, fresh=fresh
        )


class RecurrentPPOAgent(SB3Agent):
    """LSTM + PPO from sb3-contrib; acts deterministically."""

    _defaults = RECURRENT_PPO_DEFAULTS
    _policy = "MlpLstmPolicy"

    def __init__(
        self,
        file_path: str | Path | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        *,
        fresh: bool = False,
    ) -> None:
        super().__init__(RecurrentPPO, file_path, model_kwargs, fresh=fresh)
        self._lstm_states: tuple[np.ndarray, ...] | None = None
        self._episode_starts = np.ones((1,), dtype=bool)

    def reset(self) -> None:
        self._episode_starts = np.ones((1,), dtype=bool)

    def predict(self, obs: np.ndarray) -> np.ndarray:
        action, self._lstm_states = self.model.predict(
            obs, state=self._lstm_states, episode_start=self._episode_starts, deterministic=True
        )
        self._episode_starts = np.zeros((1,), dtype=bool)
        return action
