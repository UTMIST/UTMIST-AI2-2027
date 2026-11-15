"""Self-play: face checkpoints of the agent that is being trained."""

import logging
from abc import abstractmethod
from pathlib import Path
from typing import Protocol

from ai2.agents import Agent, AgentEnv, ConstantAgent
from ai2.training.checkpoints import CheckpointDirectory
from ai2.training.opponents import Opponent

logger = logging.getLogger(__name__)


class CheckpointAgentFactory(Protocol):
    """Builds an agent that loads the given checkpoint, such as `SB3Agent` or a `TrainableAgent` subclass."""

    def __call__(self, *, file_path: Path) -> Agent: ...


class SelfPlayOpponent(Opponent):
    """Loads a checkpoint chosen by `_choose` through `agent_factory(file_path=...)`.

    The directory is read afresh at every episode, so checkpoints saved while training runs (possibly in
    another process) are picked up. Plays as an idle `ConstantAgent` while no checkpoint exists, or the
    chosen one vanished (rotated away) or is unreadable.
    """

    def __init__(self, agent_factory: CheckpointAgentFactory, checkpoints: CheckpointDirectory) -> None:
        self._agent_factory = agent_factory
        self._checkpoints = checkpoints

    @abstractmethod
    def _choose(self, checkpoints: CheckpointDirectory) -> Path | None: ...

    def create(self, env: AgentEnv) -> Agent:
        path = self._choose(self._checkpoints)
        if path is None:
            logger.warning("No self-play checkpoint saved yet; defaulting to a constant agent")
        else:
            try:
                opponent = self._agent_factory(file_path=path)
                opponent.get_env_info(env)
            except (FileNotFoundError, ValueError) as error:
                logger.warning(
                    "Self-play checkpoint %s unusable (%s); defaulting to a constant agent", path, error
                )
            else:
                return opponent
        fallback = ConstantAgent()
        fallback.get_env_info(env)
        return fallback


class SelfPlayLatest(SelfPlayOpponent):
    def _choose(self, checkpoints: CheckpointDirectory) -> Path | None:
        return checkpoints.latest()


class SelfPlayRandom(SelfPlayOpponent):
    def _choose(self, checkpoints: CheckpointDirectory) -> Path | None:
        return checkpoints.random()
