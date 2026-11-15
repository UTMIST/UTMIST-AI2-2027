"""Choosing who the learning agent plays against: weighted opponent strategies, re-sampled every episode."""

import logging
import random
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

from ai2.agents import Agent, AgentEnv, ConstantAgent, RandomAgent

logger = logging.getLogger(__name__)

AgentFactory = Callable[[], Agent]


class Opponent(ABC):
    """Strategy that builds a ready-to-play opponent for an environment."""

    @abstractmethod
    def create(self, env: AgentEnv) -> Agent: ...


class AgentOpponent(Opponent):
    """A fresh instance of an agent class (or any zero-argument factory) each episode."""

    def __init__(self, factory: AgentFactory) -> None:
        self._factory = factory

    def create(self, env: AgentEnv) -> Agent:
        agent = self._factory()
        agent.get_env_info(env)
        return agent


class WeightedOpponent(NamedTuple):
    """An opponent strategy and its relative weight in an `OpponentsCfg`."""

    weight: float
    opponent: Opponent


def _default_opponents() -> dict[str, WeightedOpponent]:
    return {
        "random_agent": WeightedOpponent(0.8, AgentOpponent(RandomAgent)),
        "constant_agent": WeightedOpponent(0.2, AgentOpponent(ConstantAgent)),
    }


@dataclass
class OpponentsCfg:
    """Named opponents with relative weights."""

    opponents: Mapping[str, WeightedOpponent] = field(default_factory=_default_opponents)

    def __post_init__(self) -> None:
        if not self.opponents:
            raise ValueError("OpponentsCfg needs at least one opponent")
        if any(entry.weight < 0 for entry in self.opponents.values()) or self.total_weight <= 0:
            raise ValueError("Opponent weights must be non-negative with a positive sum")

    @property
    def total_weight(self) -> float:
        return sum(entry.weight for entry in self.opponents.values())

    def sample(self, env: AgentEnv) -> Agent:
        """Draw an opponent by weight with the global `random` module and build it for `env`."""
        name = random.choices(
            list(self.opponents), weights=[entry.weight for entry in self.opponents.values()]
        )[0]
        logger.info("Selected opponent %s", name)
        return self.opponents[name].opponent.create(env)
