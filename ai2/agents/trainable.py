"""Agents backed by a Stable-Baselines3 model that can be trained, saved and loaded."""

import io
from abc import abstractmethod
from pathlib import Path
from typing import Any

import gymnasium
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from ai2.agents.base import Agent
from ai2.agents.device import CPU
from ai2.agents.model_path import ModelNotFoundError, resolve_model_path


class TrainableAgent(Agent):
    """An agent whose policy is an SB3 model.

    With `file_path` the agent loads that checkpoint and raises `ModelNotFoundError` if it is missing.
    Without one it loads what `_download_model` fetches into `model_dir`, or starts a new untrained
    model when that returns None. `fresh=True` skips the download, for training from scratch.

    The model lives on `device`, the CPU unless the trainer sets another: one observation at a time
    (matches, self-play opponents) is faster there than on an accelerator.
    """

    def __init__(self, file_path: str | Path | None = None, *, fresh: bool = False) -> None:
        super().__init__()
        if file_path is not None and fresh:
            raise ValueError("pass either file_path or fresh=True, not both")
        self._file_path = None if file_path is None else Path(file_path)
        self._fresh = fresh
        self._model_dir = Path()
        self._device = CPU
        self._model: BaseAlgorithm | None = None

    @property
    def file_path(self) -> Path | None:
        return self._file_path

    @property
    def model_dir(self) -> Path:
        """Where `_download_model` should put files; the current directory unless the host sets it."""
        return self._model_dir

    @model_dir.setter
    def model_dir(self, directory: Path) -> None:
        self._model_dir = directory

    @property
    def device(self) -> torch.device:
        """Where the model runs; set it before `get_env_info` or let `learn` move the model."""
        return self._device

    @device.setter
    def device(self, device: torch.device) -> None:
        self._device = device

    @property
    def model(self) -> BaseAlgorithm:
        if self._model is None:
            raise RuntimeError(f"{type(self).__name__} has no model yet; call get_env_info() first")
        return self._model

    def save(self, file_path: str | Path) -> None:
        self.model.save(file_path)

    def learn(
        self,
        env: VecEnv,
        total_timesteps: int,
        *,
        log_interval: int = 1,
        verbose: int = 0,
        callback: BaseCallback | None = None,
    ) -> None:
        """Train for `total_timesteps` more steps, continuing the model's own step count."""
        self.prepare_learning(env, verbose=verbose).learn(
            total_timesteps=total_timesteps,
            log_interval=log_interval,
            callback=callback,
            reset_num_timesteps=False,
        )

    def prepare_learning(self, env: VecEnv, *, verbose: int = 0) -> BaseAlgorithm:
        """The model set up to learn from `env`; reloaded for another env count or device."""
        model = self._model_for(env)
        model.set_env(env)
        model.verbose = verbose
        return model

    @abstractmethod
    def _new_model(self, env: gymnasium.Env[Any, Any]) -> BaseAlgorithm: ...

    @abstractmethod
    def _load_model(self, source: Path | io.BufferedIOBase, env: VecEnv | None = None) -> BaseAlgorithm: ...

    def _download_model(self, directory: Path) -> Path | None:  # noqa: ARG002 - override point
        """Fetch the agent's model into `directory` and return its path; None when it has nothing to fetch."""
        return None

    def _model_for(self, env: VecEnv) -> BaseAlgorithm:
        """The model, reloaded when `env` has another number of envs or the device changed.

        SB3 sizes the rollout buffer and recurrent state from the env a model is built with and
        `set_env` refuses a different `num_envs`; loading with the new env is its supported way across.
        """
        model = self.model
        if model.n_envs == env.num_envs and model.device == self._device:
            return model
        snapshot = io.BytesIO()
        model.save(snapshot)
        snapshot.seek(0)
        self._model = self._load_model(snapshot, env)
        return self._model

    def _initialize(self) -> None:
        path = self._file_path
        if path is None and not self._fresh:
            path = self._download_model(self._model_dir)
        if path is not None:
            self._model = self._load_model(resolve_model_path(path))
        elif isinstance(self.env, gymnasium.Env):
            self._model = self._new_model(self.env)
        elif self._fresh:
            raise ModelNotFoundError(
                f"{type(self).__name__}(fresh=True) needs a gymnasium env to build a model, not a match env"
            )
        else:
            raise ModelNotFoundError(
                f"{type(self).__name__} has no model to play with; pass file_path or provide a download"
            )
