"""Checkpoints of the model being trained: a directory every process can read, and the callback writing it."""

import io
import logging
import random
import re
import shutil
from enum import Enum
from pathlib import Path

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback

logger = logging.getLogger(__name__)


class CheckpointMode(Enum):
    FORCE = 0
    """Start a fresh run: any existing checkpoints of this run are deleted."""
    RESUME = 1
    """Continue a run: existing checkpoints (oldest dropped beyond `max_saved`) are kept."""


class CheckpointDirectory:
    """`{save_path}/{run_name}/{name_prefix}_{steps}_steps.zip`, keeping the newest `max_saved` (None: all).

    The disk is the only state, so copies of this object in other processes always see the files as
    they are now: a checkpoint saved or rotated away by the trainer shows up on the next call.
    """

    def __init__(
        self,
        save_path: str | Path = "checkpoints",
        run_name: str = "experiment_1",
        *,
        max_saved: int | None = 20,
        name_prefix: str = "rl_model",
        mode: CheckpointMode = CheckpointMode.FORCE,
    ) -> None:
        if max_saved is not None and max_saved < 1:
            raise ValueError("max_saved must be at least 1, or None to keep every checkpoint")
        self._path = Path(save_path) / run_name
        self._max_saved = max_saved
        self._name_prefix = name_prefix
        self._steps_in_name = re.compile(rf"^{re.escape(name_prefix)}_(\d+)_steps\.zip$")

        if mode is CheckpointMode.FORCE:
            if self._path.exists():
                logger.warning("CheckpointMode.FORCE: clearing %s", self._path)
                shutil.rmtree(self._path)
            self._path.mkdir(parents=True)

    @property
    def path(self) -> Path:
        return self._path

    def checkpoints(self) -> list[Path]:
        """The kept checkpoints, oldest first; empty while the run has none."""
        files = self._on_disk()
        return files if self._max_saved is None else files[-self._max_saved :]

    def latest(self) -> Path | None:
        files = self.checkpoints()
        return files[-1] if files else None

    def random(self) -> Path | None:
        files = self.checkpoints()
        return random.choice(files) if files else None

    def save(self, model: BaseAlgorithm) -> Path:
        """Write `model` under its step count and delete checkpoints beyond `max_saved`.

        The file appears atomically, so a reader never sees a half-written checkpoint.
        """
        target = self._path / f"{self._name_prefix}_{model.num_timesteps}_steps.zip"
        logger.info("Saving model to %s", target)
        snapshot = io.BytesIO()
        model.save(snapshot)
        self._path.mkdir(parents=True, exist_ok=True)
        pending = target.with_name(target.name + ".tmp")
        pending.write_bytes(snapshot.getvalue())
        pending.replace(target)
        if self._max_saved is not None:
            for stale in self._on_disk()[: -self._max_saved]:
                stale.unlink(missing_ok=True)
        return target

    def _on_disk(self) -> list[Path]:
        try:
            numbered = [
                (int(match.group(1)), file)
                for file in self._path.iterdir()
                if (match := self._steps_in_name.match(file.name))
            ]
        except FileNotFoundError:
            return []
        return [file for _, file in sorted(numbered)]


class SaveHandler(BaseCallback):
    """SB3 callback saving the model each time `save_freq` steps have passed, and when training ends.

    The model's step count advances by `num_envs` per update of the envs, so a multiple of
    `save_freq` can be stepped over; the save is due whenever the count enters a new multiple.
    """

    def __init__(self, directory: CheckpointDirectory, save_freq: int = 10_000) -> None:
        super().__init__()
        if save_freq < 1:
            raise ValueError("save_freq must be at least 1")
        self._directory = directory
        self._save_freq = save_freq
        self._periods_saved = 0

    def _on_training_start(self) -> None:
        self._periods_saved = self.num_timesteps // self._save_freq

    def _on_step(self) -> bool:
        period = self.num_timesteps // self._save_freq
        if period > self._periods_saved:
            self._periods_saved = period
            self._directory.save(self.model)
        return True

    def _on_training_end(self) -> None:
        self._directory.save(self.model)
