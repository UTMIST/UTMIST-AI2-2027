"""The `train` entry point: self-play PPO-style training with checkpoints and a learning-curve plot."""

import logging
import tempfile
import time
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.vec_env import VecEnv

from ai2.agents import TrainableAgent, resolve_device
from ai2.game import CameraResolution
from ai2.training.checkpoints import CheckpointDirectory, SaveHandler
from ai2.training.collection import CollectionMode, choose_collection
from ai2.training.env import SelfPlayWarehouseBrawl
from ai2.training.opponents import OpponentsCfg
from ai2.training.rewards import RewardManager
from ai2.training.rollouts import learn_in_workers
from ai2.training.vec_env import EnvFactory, build_rollout_workers, build_vec_env

logger = logging.getLogger(__name__)

SMOOTHING_WINDOW = 50


class TrainLogging(Enum):
    NONE = 0
    """No monitor log."""
    TO_FILE = 1
    """Write episode rewards to a `<start time>.monitor.csv` in the log directory, one file per run."""
    PLOT = 2
    """Write the monitor log and plot the learning curve when training ends."""


def plot_results(log_dir: Path, title: str = "Learning Curve") -> Path | None:
    """Plot the smoothed episode rewards of every `*monitor.csv` in `log_dir`; None if there are none yet."""
    timesteps, rewards = ts2xy(load_results(str(log_dir)), "timesteps")
    if len(rewards) == 0:
        logger.warning("No finished episodes in %s; skipping the learning-curve plot", log_dir)
        return None
    window = min(SMOOTHING_WINDOW, len(rewards))
    smoothed = np.convolve(rewards, np.ones(window) / window, "valid")
    timesteps = timesteps[len(timesteps) - len(smoothed) :]

    figure = Figure()
    axes = figure.subplots()
    axes.plot(timesteps, smoothed)
    axes.set_xlabel("Number of Timesteps")
    axes.set_ylabel("Rewards")
    axes.set_title(f"{title} Smoothed")
    output = log_dir / f"{title}.png"
    figure.savefig(output)
    return output


def train(
    agent: TrainableAgent,
    make_reward_manager: Callable[[], RewardManager],
    checkpoints: CheckpointDirectory | None = None,
    opponent_cfg: OpponentsCfg | None = None,
    resolution: CameraResolution = CameraResolution.LOW,
    *,
    num_envs: int = 1,
    device: str | None = None,
    save_freq: int = 10_000,
    train_timesteps: int = 400_000,
    train_logging: TrainLogging = TrainLogging.PLOT,
    log_dir: Path | None = None,
    collection: CollectionMode | None = None,
) -> None:
    """Train `agent` against `opponent_cfg`, saving to `checkpoints` (also on Ctrl-C and at the end).

    `num_envs` copies of the env collect experience at once, each in its own process when above one;
    `make_reward_manager` is called once per copy. The agent's policy runs on `device`: the best
    accelerator available when None (see `resolve_device`). An already initialised agent keeps
    training from where it is, even if it was trained with another number of envs.

    With several envs the workers also run a copy of the policy and send back finished trajectories
    whenever the algorithm allows it (plain PPO and A2C); the others make the trainer predict every frame.
    `collection` forces one of the two (see `CollectionMode`); the choice is logged.

    Monitor logs go to `log_dir`, defaulting to the run's checkpoint folder or else a fresh temp folder.
    """
    if num_envs < 1:
        raise ValueError("num_envs must be at least 1")
    monitor_file = None
    if train_logging is not TrainLogging.NONE:
        if log_dir is None:
            log_dir = checkpoints.path if checkpoints else Path(tempfile.mkdtemp(prefix="ai2-train-"))
        log_dir.mkdir(parents=True, exist_ok=True)
        monitor_file = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.monitor.csv"

    agent.device = resolve_device(device)
    if not agent.initialized:
        agent.get_env_info(SelfPlayWarehouseBrawl(resolution=resolution))
    mode = choose_collection(agent.model, num_envs, collection)
    make_env = EnvFactory(make_reward_manager, opponent_cfg, resolution)
    workers = build_rollout_workers(make_env, num_envs) if mode is CollectionMode.IN_WORKERS else None
    vec_env: VecEnv = workers if workers is not None else build_vec_env(make_env, num_envs, monitor_file)
    try:
        callback = None if checkpoints is None else SaveHandler(checkpoints, save_freq)
        if workers is not None:
            model = agent.prepare_learning(workers, verbose=1)
            learn_in_workers(model, workers, train_timesteps, callback=callback, monitor_file=monitor_file)
        else:
            agent.learn(vec_env, total_timesteps=train_timesteps, verbose=1, callback=callback)
    except KeyboardInterrupt:
        if checkpoints is None:
            logger.warning("Training interrupted; no checkpoint directory, so the model is not saved")
        else:
            logger.warning("Training interrupted; saving the current model")
            checkpoints.save(agent.model)
    finally:
        vec_env.close()

    if log_dir is not None and train_logging is TrainLogging.PLOT:
        plot_results(log_dir)
