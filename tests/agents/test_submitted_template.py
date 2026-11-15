from pathlib import Path

import numpy as np
import pytest

from ai2.agents import MLPExtractor, ModelNotFoundError, model_path
from ai2.training import SelfPlayWarehouseBrawl
from user import my_agent
from user.my_agent import SubmittedAgent


def test_the_submission_starts_from_scratch_with_the_template_network_for_training(
    gym_env: SelfPlayWarehouseBrawl,
) -> None:
    agent = SubmittedAgent(fresh=True)
    agent.get_env_info(gym_env)

    assert isinstance(agent.model.policy.features_extractor, MLPExtractor)


def test_the_unconfigured_template_reports_that_it_has_no_model(
    gym_env: SelfPlayWarehouseBrawl, tmp_path: Path
) -> None:
    agent = SubmittedAgent()
    agent.model_dir = tmp_path
    with pytest.raises(ModelNotFoundError):
        agent.get_env_info(gym_env)


def test_the_submission_downloads_its_model_into_its_model_dir_and_plays_with_it(
    gym_env: SelfPlayWarehouseBrawl, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained = SubmittedAgent(fresh=True)
    trained.get_env_info(gym_env)
    trained.save(tmp_path / "trained.zip")

    def download(*, id: str, output: str, quiet: bool) -> str:
        assert id == "drive-id"
        Path(output).write_bytes((tmp_path / "trained.zip").read_bytes())
        return output

    monkeypatch.setattr(model_path.gdown, "download", download)
    monkeypatch.setattr(my_agent, "MODEL_DRIVE_ID", "drive-id")
    agent = SubmittedAgent()
    agent.model_dir = tmp_path / "participant"

    agent.get_env_info(gym_env)

    assert (tmp_path / "participant" / my_agent.MODEL_FILE).is_file()
    assert gym_env.action_space.contains(agent.predict(gym_env.reset()[0]).astype(np.float32))
