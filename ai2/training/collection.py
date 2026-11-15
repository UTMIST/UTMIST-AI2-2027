"""How a training run collects experience, decided in one place."""

import logging
from enum import Enum

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

logger = logging.getLogger(__name__)


class CollectionMode(Enum):
    IN_PROCESS = 0
    """One env in the training process, SB3's own loop."""
    PER_FRAME = 1
    """Envs in worker processes; the training process runs the policy on every frame's observations."""
    IN_WORKERS = 2
    """Envs in worker processes that also run a copy of the policy and send back whole trajectories."""


def unsupported_in_workers(model: BaseAlgorithm) -> str | None:
    """Why `model`'s rollouts cannot be collected by workers, or None when they can.

    Workers replay `OnPolicyAlgorithm.collect_rollouts` into a plain `RolloutBuffer`; anything with
    state of its own during collection (recurrent policies, gSDE noise) or off-policy needs the trainer.
    """
    if not isinstance(model, OnPolicyAlgorithm):
        return f"{type(model).__name__} is not an on-policy algorithm"
    if type(model).collect_rollouts is not OnPolicyAlgorithm.collect_rollouts:
        return f"{type(model).__name__} collects rollouts in its own way"
    if type(model.rollout_buffer) is not RolloutBuffer:
        return f"{type(model.rollout_buffer).__name__} is not a plain RolloutBuffer"
    if model.use_sde:
        return "use_sde=True keeps exploration noise in the trainer"
    return None


def choose_collection(
    model: BaseAlgorithm, num_envs: int, requested: CollectionMode | None
) -> CollectionMode:
    """The mode to train in: `requested`, or the fastest one `model` supports; the choice is logged."""
    if num_envs == 1:
        if requested not in (None, CollectionMode.IN_PROCESS):
            raise ValueError(f"{requested} needs more than one env")
        mode = CollectionMode.IN_PROCESS
    elif requested is CollectionMode.IN_PROCESS:
        raise ValueError(f"{requested} runs a single env, not {num_envs}")
    elif requested is CollectionMode.PER_FRAME:
        mode = requested
    elif (reason := unsupported_in_workers(model)) is None:
        mode = CollectionMode.IN_WORKERS
    elif requested is CollectionMode.IN_WORKERS:
        raise ValueError(f"cannot collect in workers: {reason}")
    else:
        logger.info("Collecting per frame instead of in workers: %s", reason)
        mode = CollectionMode.PER_FRAME
    logger.info("Experience collection: %s with %d env(s)", mode.name, num_envs)
    return mode
