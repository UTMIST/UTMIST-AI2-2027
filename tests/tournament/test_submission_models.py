import sys
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

from ai2.agents import SB3Agent
from ai2.tournament import Side, load_agent_class, load_submission
from ai2.training import SelfPlayWarehouseBrawl
from tests.tournament.submissions import write_submission

TINY = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}

SUBMISSION_WITH_ITS_OWN_NETWORK = f"""
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from ai2.agents import CustomAgent


class TinyExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=8):
        super().__init__(observation_space, features_dim)
        self.net = nn.Sequential(nn.Linear(observation_space.shape[0], features_dim), nn.Tanh())

    def forward(self, obs):
        return self.net(obs)


class SubmittedAgent(CustomAgent):
    def __init__(self, file_path=None, *, fresh=False):
        super().__init__(PPO, file_path, extractor=TinyExtractor, model_kwargs={TINY!r}, fresh=fresh)
"""


def test_a_network_defined_in_the_submission_loads_in_a_fresh_process_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = SelfPlayWarehouseBrawl()
    folder = tmp_path / "participant"
    submission = write_submission(folder, SUBMISSION_WITH_ITS_OWN_NETWORK)

    # Training imports the file as a plain module, so SB3 pickles the network as `my_agent.TinyExtractor`.
    monkeypatch.syspath_prepend(str(folder))
    training_module = __import__("my_agent")
    trained = training_module.SubmittedAgent(fresh=True)
    trained.get_env_info(env)
    trained.save(tmp_path / "rl-model.zip")

    # The server has neither that module nor that path, and loads the file under its own module name.
    monkeypatch.delitem(sys.modules, "my_agent")
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != str(folder)])
    with pytest.raises(ModuleNotFoundError):
        PPO.load(tmp_path / "rl-model.zip")

    agent = load_agent_class(submission)(file_path=tmp_path / "rl-model.zip")
    agent.get_env_info(env)

    assert type(agent.model.policy.features_extractor).__name__ == "TinyExtractor"
    assert env.action_space.contains(agent.predict(env.reset()[0]).astype(np.float32))


def submission_that_downloads(directory: Path, source_model: Path) -> Path:
    return write_submission(
        directory,
        f"""
import shutil
from pathlib import Path
from ai2.agents import SB3Agent

class SubmittedAgent(SB3Agent):
    def _download_model(self, directory):
        return Path(shutil.copy({str(source_model)!r}, directory / "rl-model.zip"))
""",
    )


def test_each_submission_downloads_into_its_own_folder_and_never_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = SelfPlayWarehouseBrawl()
    source = SB3Agent(model_kwargs=TINY)
    source.get_env_info(env)
    source.save(tmp_path / "source.zip")
    alice = submission_that_downloads(tmp_path / "alice", tmp_path / "source.zip")
    bob = submission_that_downloads(tmp_path / "bob", tmp_path / "source.zip")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    for path, side in ((alice, Side.ONE), (bob, Side.TWO)):
        load_submission(path, side).get_env_info(env)
    chosen = tmp_path / "chosen"
    load_submission(alice, Side.ONE, model_dir=chosen).get_env_info(env)

    assert (tmp_path / "alice" / "rl-model.zip").is_file()
    assert (tmp_path / "bob" / "rl-model.zip").is_file()
    assert (chosen / "rl-model.zip").is_file()
    assert list(elsewhere.iterdir()) == []
