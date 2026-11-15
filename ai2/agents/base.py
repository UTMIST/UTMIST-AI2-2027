"""The Agent contract shared by scripted, learned and submitted agents."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Protocol

import gymnasium
import numpy as np
from gymnasium import spaces

from ai2.game import ActHelper, ObsHelper


class AgentEnv(Protocol):
    """What an agent needs from an environment: its spaces and the helpers that decode them."""

    @property
    def observation_space(self) -> spaces.Space[Any]: ...
    @property
    def action_space(self) -> spaces.Space[Any]: ...
    @property
    def obs_helper(self) -> ObsHelper: ...
    @property
    def act_helper(self) -> ActHelper: ...


@dataclass(frozen=True)
class _Binding:
    env: gymnasium.Env[Any, Any] | AgentEnv
    observation_space: spaces.Space[Any]
    action_space: spaces.Space[Any]
    obs_helper: ObsHelper
    act_helper: ActHelper


class Agent(ABC):
    """Template Method: subclasses implement `predict` and may override the optional hooks.

    `get_env_info` binds the agent to an environment and then calls `_initialize`. A scripted agent
    needs nothing more; a learned one should subclass `TrainableAgent`.
    """

    def __init__(self) -> None:
        self._binding: _Binding | None = None
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def env(self) -> gymnasium.Env[Any, Any] | AgentEnv:
        return self._bound().env

    @property
    def observation_space(self) -> spaces.Space[Any]:
        return self._bound().observation_space

    @property
    def action_space(self) -> spaces.Space[Any]:
        return self._bound().action_space

    @property
    def obs_helper(self) -> ObsHelper:
        return self._bound().obs_helper

    @property
    def act_helper(self) -> ActHelper:
        return self._bound().act_helper

    def get_env_info(self, env: AgentEnv | gymnasium.Wrapper[Any, Any, Any, Any]) -> None:
        spaces_source: AgentEnv = env.unwrapped if isinstance(env, gymnasium.Wrapper) else env  # type: ignore[assignment]
        self._binding = _Binding(
            env=env,
            observation_space=spaces_source.observation_space,
            action_space=spaces_source.action_space,
            obs_helper=spaces_source.obs_helper,
            act_helper=spaces_source.act_helper,
        )
        self._initialize()
        self._initialized = True

    @abstractmethod
    def predict(self, obs: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None:  # noqa: B027 - optional hook
        """Clear per-episode state; called by the runners at the start of every episode."""

    def _initialize(self) -> None:  # noqa: B027 - optional hook
        """Build whatever needs the environment's spaces, once it is known."""

    def _bound(self) -> _Binding:
        if self._binding is None:
            raise RuntimeError(f"{type(self).__name__} is not bound to an environment; call get_env_info()")
        return self._binding
