import random
from pathlib import Path

import numpy as np
import pytest

from ai2.game import WarehouseBrawl
from tests.training.golden_reward_config import recorded_reward_manager

FIXTURES = Path(__file__).parents[1] / "golden" / "fixtures"


@pytest.mark.parametrize("seed", range(6))
def test_default_reward_manager_reproduces_recorded_rewards(seed: int) -> None:
    golden = np.load(FIXTURES / f"trajectory_seed{seed}.npz")
    random.seed(seed)
    env = WarehouseBrawl(max_timesteps=10**9)
    manager = recorded_reward_manager()
    manager.subscribe_signals(env)
    env.reset()

    rewards = []
    for action_1, action_2 in golden["actions"]:
        env.step({0: action_1, 1: action_2})
        rewards.append(manager.process(env))

    np.testing.assert_allclose(rewards, golden["manager_rewards"], rtol=0, atol=1e-9)
