from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

from ai2.agents import CustomAgent, ModelNotFoundError, RecurrentPPOAgent, SB3Agent
from ai2.agents.sb3 import steps_per_env
from ai2.game import WarehouseBrawl
from ai2.training import SelfPlayWarehouseBrawl

TINY_PPO = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}
TINY_LSTM = {
    "n_steps": 64,
    "batch_size": 32,
    "n_epochs": 1,
    "policy_kwargs": {"lstm_hidden_size": 8, "net_arch": [8]},
}


class DownloadingAgent(SB3Agent):
    downloads = 0

    def _download_model(self, directory: Path) -> Path | None:
        self.downloads += 1
        return directory / "fetched.zip"


def saved_model(env: SelfPlayWarehouseBrawl, path: Path) -> Path:
    agent = SB3Agent(model_kwargs=TINY_PPO)
    agent.get_env_info(env)
    agent.save(path)
    return path


def test_a_requested_checkpoint_that_does_not_exist_is_an_error(
    gym_env: SelfPlayWarehouseBrawl, tmp_path: Path
) -> None:
    agent = SB3Agent(file_path=tmp_path / "gone.zip")
    with pytest.raises(ModelNotFoundError):
        agent.get_env_info(gym_env)
    assert not agent.initialized


def test_a_saved_checkpoint_loads_with_the_same_weights(
    gym_env: SelfPlayWarehouseBrawl, tmp_path: Path
) -> None:
    path = saved_model(gym_env, tmp_path / "m")
    original = SB3Agent(file_path=path)
    original.get_env_info(gym_env)

    loaded = SB3Agent(file_path=tmp_path / "m.zip")
    loaded.get_env_info(gym_env)

    obs = gym_env.reset()[0]
    deterministic = [a.model.predict(obs, deterministic=True)[0] for a in (original, loaded)]
    np.testing.assert_array_equal(*deterministic)


def test_file_path_and_fresh_are_mutually_exclusive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="fresh"):
        SB3Agent(file_path=tmp_path / "m.zip", fresh=True)


def test_without_a_file_the_download_hook_decides_and_fresh_skips_it(
    gym_env: SelfPlayWarehouseBrawl, tmp_path: Path
) -> None:
    saved_model(gym_env, tmp_path / "fetched.zip")

    downloading = DownloadingAgent(model_kwargs=TINY_PPO)
    downloading.model_dir = tmp_path
    downloading.get_env_info(gym_env)
    assert downloading.downloads == 1 and downloading.model.num_timesteps == 0

    fresh = DownloadingAgent(model_kwargs=TINY_PPO, fresh=True)
    fresh.get_env_info(gym_env)
    assert fresh.downloads == 0


def test_a_missing_download_is_an_error(gym_env: SelfPlayWarehouseBrawl, tmp_path: Path) -> None:
    agent = DownloadingAgent(model_kwargs=TINY_PPO)
    agent.model_dir = tmp_path
    with pytest.raises(ModelNotFoundError):
        agent.get_env_info(gym_env)


def test_a_match_environment_cannot_build_a_model_so_a_missing_one_is_reported(env: WarehouseBrawl) -> None:
    with pytest.raises(ModelNotFoundError, match="no model"):
        SB3Agent().get_env_info(env)


def test_custom_agent_keeps_user_policy_kwargs_next_to_its_extractor(gym_env: SelfPlayWarehouseBrawl) -> None:
    agent = CustomAgent(
        extractor=FlattenExtractor,
        model_kwargs={**TINY_PPO, "policy_kwargs": {"net_arch": [16]}},
        fresh=True,
    )
    agent.get_env_info(gym_env)

    assert isinstance(agent.model.policy.features_extractor, FlattenExtractor)
    assert agent.model.policy.net_arch == [16]  # type: ignore[attr-defined]


def test_a_fresh_agent_cannot_build_a_model_inside_a_match_and_says_so(env: WarehouseBrawl) -> None:
    with pytest.raises(ModelNotFoundError, match="fresh=True"):
        SB3Agent(fresh=True).get_env_info(env)


def test_recurrent_agent_loads_a_network_defined_only_in_the_submission(
    gym_env: SelfPlayWarehouseBrawl, tmp_path: Path
) -> None:
    class Extractor(FlattenExtractor):
        pass

    policy_kwargs = {**TINY_LSTM["policy_kwargs"], "features_extractor_class": Extractor}
    agent = RecurrentPPOAgent(model_kwargs={**TINY_LSTM, "policy_kwargs": policy_kwargs}, fresh=True)
    agent.get_env_info(gym_env)
    agent.save(tmp_path / "lstm.zip")

    class Replacement(FlattenExtractor):
        pass

    loaded = RecurrentPPOAgent(
        file_path=tmp_path / "lstm.zip",
        model_kwargs={
            "policy_kwargs": {**TINY_LSTM["policy_kwargs"], "features_extractor_class": Replacement}
        },
    )
    loaded.get_env_info(gym_env)

    assert isinstance(loaded.model.policy.features_extractor, Replacement)


def test_recurrent_agent_trains_saves_loads_and_predicts_with_lstm_state(
    gym_env: SelfPlayWarehouseBrawl, tmp_path: Path
) -> None:
    agent = RecurrentPPOAgent(model_kwargs=TINY_LSTM, fresh=True)
    agent.get_env_info(gym_env)
    agent.learn(DummyVecEnv([lambda: gym_env]), total_timesteps=64)
    agent.save(tmp_path / "lstm.zip")

    loaded = RecurrentPPOAgent(file_path=tmp_path / "lstm.zip")
    loaded.get_env_info(gym_env)
    obs = gym_env.reset()[0]
    first, second = loaded.predict(obs), loaded.predict(obs)
    loaded.reset()
    after_reset = loaded.predict(obs)

    assert loaded.model.num_timesteps == agent.model.num_timesteps >= 64
    assert gym_env.action_space.contains(first.astype(np.float32))
    np.testing.assert_array_equal(first, after_reset)
    assert second.shape == first.shape


def test_n_steps_is_the_whole_rollout_split_over_the_training_envs(gym_env: SelfPlayWarehouseBrawl) -> None:
    agent = SB3Agent(model_kwargs={**TINY_PPO, "n_steps": 90, "batch_size": 30}, fresh=True)
    agent.get_env_info(gym_env)
    assert agent.model.n_steps == 90

    agent.learn(DummyVecEnv([SelfPlayWarehouseBrawl] * 3), total_timesteps=90)

    assert agent.model.n_envs == 3 and agent.model.n_steps == 30
    assert agent.model.num_timesteps == 90


def test_a_rollout_is_split_evenly_and_never_below_one_step_per_env() -> None:
    assert steps_per_env(8100, 9) == 900 and steps_per_env(10, 3) == 3
    with pytest.raises(ValueError, match="fewer than one step"):
        steps_per_env(3, 4)


def test_a_batch_larger_than_the_rollout_is_rejected(gym_env: SelfPlayWarehouseBrawl) -> None:
    agent = SB3Agent(model_kwargs={**TINY_PPO, "n_steps": 64, "batch_size": 128}, fresh=True)
    agent.get_env_info(gym_env)
    with pytest.raises(ValueError, match="batch_size"):
        agent.learn(DummyVecEnv([SelfPlayWarehouseBrawl] * 2), total_timesteps=64)
