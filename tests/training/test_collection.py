import logging
from collections.abc import Callable

import gymnasium
import pytest
from sb3_contrib import RecurrentPPO
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm

from ai2.training.collection import CollectionMode, choose_collection


def ppo() -> BaseAlgorithm:
    return PPO("MlpPolicy", "CartPole-v1", n_steps=8, batch_size=8)


def a2c() -> BaseAlgorithm:
    return A2C("MlpPolicy", "CartPole-v1", n_steps=8)


def gsde_ppo() -> BaseAlgorithm:
    return PPO("MlpPolicy", gymnasium.make("Pendulum-v1"), n_steps=8, batch_size=8, use_sde=True)


def recurrent_ppo() -> BaseAlgorithm:
    return RecurrentPPO("MlpLstmPolicy", "CartPole-v1", n_steps=8, batch_size=8)


def dqn() -> BaseAlgorithm:
    return DQN("MlpPolicy", "CartPole-v1", learning_starts=10)


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (ppo, CollectionMode.IN_WORKERS),
        (a2c, CollectionMode.IN_WORKERS),
        (gsde_ppo, CollectionMode.PER_FRAME),
        (recurrent_ppo, CollectionMode.PER_FRAME),
        (dqn, CollectionMode.PER_FRAME),
    ],
)
def test_algorithms_that_cannot_replay_plain_rollouts_fall_back_to_per_frame_collection(
    build: Callable[[], BaseAlgorithm], expected: CollectionMode, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        assert choose_collection(build(), 2, None) is expected
    assert expected.name in caplog.text


def test_a_single_env_always_runs_in_process() -> None:
    assert choose_collection(ppo(), 1, None) is CollectionMode.IN_PROCESS
    with pytest.raises(ValueError, match="more than one env"):
        choose_collection(ppo(), 1, CollectionMode.IN_WORKERS)


def test_requesting_what_the_algorithm_cannot_do_is_an_error_but_per_frame_is_always_allowed() -> None:
    with pytest.raises(ValueError, match="own way"):
        choose_collection(recurrent_ppo(), 2, CollectionMode.IN_WORKERS)
    assert choose_collection(ppo(), 2, CollectionMode.PER_FRAME) is CollectionMode.PER_FRAME
