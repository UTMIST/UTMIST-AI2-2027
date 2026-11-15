"""Your tournament submission: this file must define `SubmittedAgent`, a subclass of `Agent`.

Which base class to subclass:
  * a scripted agent: subclass `Agent` and write `predict(obs) -> action` (see `ai2.agents.BasedAgent`);
  * a learned agent: subclass `TrainableAgent` (or `CustomAgent`, as below) so `user/train_agent.py` can
    train the very class you submit.

The tournament imports this file by path and constructs `SubmittedAgent()` with no arguments. It may
import `ai2` and the packages in `pyproject.toml`. Networks defined in this file work too: pass them
through `policy_kwargs` (see `CustomAgent`); the saved model then loads without the training module.

Where the trained model comes from: put its zip on Google Drive, share it publicly and set
`MODEL_DRIVE_ID`. The server downloads it into the folder holding this file; locally it goes into the
current directory as `rl-model.zip` and is reused afterwards (delete it to download again). To play or
test a local checkpoint instead, build the agent with `SubmittedAgent(file_path="checkpoints/.../x.zip")`.
"""

from pathlib import Path

from stable_baselines3 import PPO

from ai2.agents import CustomAgent, MLPExtractor, download_drive_model

MODEL_DRIVE_ID = ""
MODEL_FILE = "rl-model.zip"


class SubmittedAgent(CustomAgent):
    def __init__(self, file_path: str | Path | None = None, *, fresh: bool = False) -> None:
        """`fresh=True` starts an untrained model (training); otherwise the model is loaded or downloaded."""
        super().__init__(PPO, file_path, extractor=MLPExtractor, fresh=fresh)

    def _download_model(self, directory: Path) -> Path:
        return download_drive_model(MODEL_DRIVE_ID, directory / MODEL_FILE)
