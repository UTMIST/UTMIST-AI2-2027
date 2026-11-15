"""Building the vectorised training environment: one process per env, or one in-process env."""

import random
import signal
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecMonitor

from ai2.game import CameraResolution
from ai2.training.env import SelfPlayWarehouseBrawl
from ai2.training.opponents import OpponentsCfg
from ai2.training.rewards import RewardManager
from ai2.training.rollout_worker import PolicyBlueprint, RolloutEnv, Trajectory, Weights

CLOSE_TIMEOUT_SECONDS = 10
START_METHOD = "spawn"
POLL_SECONDS = 0.5
REPLY_TIMEOUT_SECONDS = 1800
EnvMaker = Callable[[], gymnasium.Env[Any, Any]]


@dataclass(frozen=True)
class EnvFactory:
    """Picklable recipe for one training env.

    Reward managers accumulate signal rewards, so every env builds its own from the factory.
    """

    reward_manager_factory: Callable[[], RewardManager]
    opponent_cfg: OpponentsCfg | None
    resolution: CameraResolution

    def __call__(self) -> SelfPlayWarehouseBrawl:
        return SelfPlayWarehouseBrawl(self.reward_manager_factory(), self.opponent_cfg, self.resolution)


class WorkerError(RuntimeError):
    """A worker process died or stopped answering."""


@dataclass(frozen=True)
class WorkerEnvFactory:
    """Runs in a worker process: isolates it, then builds its env (wrapped to play rollouts if asked)."""

    make_env: EnvMaker
    plays_rollouts: bool = False

    def __call__(self) -> gymnasium.Env[Any, Any]:
        # Ctrl-C reaches the whole process group; only the trainer reacts, then closes the workers.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # A forked worker would replay its parent's `random` stream, which the engine draws from.
        random.seed()
        # Every process starts torch with the same seed, and policies sample actions with it.
        torch.seed()
        # Policies predict one observation at a time; extra torch threads would only fight the other workers.
        torch.set_num_threads(1)
        env = self.make_env()
        return RolloutEnv(env) if self.plays_rollouts else env


class Workers(SubprocVecEnv):
    """`SubprocVecEnv` whose `close` also works after a worker died or while a step is in flight.

    SB3's `close` waits for replies and writes to every worker, so one crashed worker (or Ctrl-C in
    the middle of a step) leaves it raising or hanging with the other workers still running.
    """

    def close(self) -> None:
        if self.closed:
            return
        for remote in self.remotes:
            with suppress(OSError):
                remote.send(("close", None))
        for process in self.processes:
            process.join(CLOSE_TIMEOUT_SECONDS)
            if process.is_alive():
                process.terminate()
        self.closed = True


class RolloutWorkers(Workers):
    """`Workers` whose envs play whole rollouts with a local copy of the policy (see `RolloutEnv`)."""

    _in_flight = False

    def install_policy(self, blueprint: PolicyBlueprint) -> None:
        self._call("load_policy", blueprint)

    def collect(self, weights: Weights, steps: int) -> list[Trajectory]:
        """One trajectory of `steps` frames from every worker, all playing at once with `weights`."""
        return self._call("collect_rollout", weights, steps)

    def close(self) -> None:
        if self._in_flight:
            # A worker still playing sends its trajectory to nobody and so never sees the close message.
            for process in self.processes:
                process.terminate()
        super().close()

    def _call(self, method: str, *args: Any) -> list[Any]:
        self._in_flight = True
        for index, remote in enumerate(self.remotes):
            try:
                remote.send(("env_method", (method, args, {})))  # the message SubprocVecEnv.env_method sends
            except OSError as error:
                raise self._failure(index, "refused a command") from error
        replies = [self._receive(index) for index in range(len(self.remotes))]
        self._in_flight = False
        return replies

    def _receive(self, index: int) -> Any:
        remote = self.remotes[index]
        deadline = time.monotonic() + REPLY_TIMEOUT_SECONDS
        while not remote.poll(POLL_SECONDS):
            if not self.processes[index].is_alive():
                raise self._failure(index, "exited without replying")
            if time.monotonic() > deadline:
                raise self._failure(index, f"did not reply within {REPLY_TIMEOUT_SECONDS} s")
        try:
            return remote.recv()
        except EOFError as error:
            raise self._failure(index, "exited without replying") from error

    def _failure(self, index: int, what: str) -> WorkerError:
        process = self.processes[index]
        process.join(1)
        return WorkerError(f"worker {index} (pid {process.pid}, exit code {process.exitcode}) {what}")


def build_vec_env(make_env: EnvMaker, num_envs: int, monitor_file: Path | None) -> VecEnv:
    """`num_envs` copies of the env, logging finished episodes to `monitor_file` when given.

    A single env runs in this process. Several run in worker processes started with "spawn": a fresh
    interpreter per worker avoids inheriting torch threads and pygame/SDL state through fork (unsafe
    on macOS) and behaves the same on Linux, macOS and Windows, at the price of a few seconds at start.
    """
    if num_envs == 1:
        vec_env: VecEnv = DummyVecEnv([make_env])
    else:
        vec_env = Workers([WorkerEnvFactory(make_env)] * num_envs, start_method=START_METHOD)
    return VecMonitor(vec_env, None if monitor_file is None else str(monitor_file))


def build_rollout_workers(make_env: EnvMaker, num_envs: int) -> RolloutWorkers:
    """`num_envs` worker processes, each collecting its share of a rollout locally; see `RolloutWorkers`."""
    return RolloutWorkers(
        [WorkerEnvFactory(make_env, plays_rollouts=True)] * num_envs, start_method=START_METHOD
    )
