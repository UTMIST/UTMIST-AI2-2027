"""Main side of rollout collection in workers: ship weights out, assemble trajectories, run the PPO loop."""

import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import ResultsWriter
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.type_aliases import MaybeCallback

from ai2.training.collection import unsupported_in_workers
from ai2.training.rollout_worker import PolicyBlueprint, Trajectory, policy_weights
from ai2.training.vec_env import RolloutWorkers


def fill_buffer(buffer: RolloutBuffer, trajectories: Sequence[Trajectory]) -> None:
    """Store the workers' trajectories (one env each) as `collect_rollouts` would, then the advantages."""
    buffer.reset()
    observations = np.stack([t.observations for t in trajectories], axis=1)
    actions = np.stack([t.actions for t in trajectories], axis=1)
    rewards = np.stack([t.rewards for t in trajectories], axis=1)
    episode_starts = np.stack([t.episode_starts for t in trajectories], axis=1)
    values = torch.from_numpy(np.stack([t.values for t in trajectories], axis=1))
    log_probs = torch.from_numpy(np.stack([t.log_probs for t in trajectories], axis=1))
    for step in range(len(observations)):
        buffer.add(
            observations[step],
            actions[step],
            rewards[step],
            episode_starts[step],
            values[step],
            log_probs[step],
        )
    last_values = torch.tensor([t.last_value for t in trajectories])
    buffer.compute_returns_and_advantage(last_values, np.array([t.last_done for t in trajectories]))


def learn_in_workers(
    model: BaseAlgorithm,
    workers: RolloutWorkers,
    total_timesteps: int,
    *,
    callback: MaybeCallback = None,
    log_interval: int = 1,
    monitor_file: Path | None = None,
) -> None:
    """Train `model` for `total_timesteps` more steps, its envs being `workers`.

    Mirrors `OnPolicyAlgorithm.learn`, with collection replaced: every rollout the workers get the
    current weights, each plays `model.n_steps` frames alone and returns them, so every frame still comes
    from the policy being updated. Callbacks see the frames replayed one by one afterwards (only
    `num_timesteps` is meaningful then), with the weights the rollout was played with.
    """
    reason = unsupported_in_workers(model)
    if reason or not isinstance(model, OnPolicyAlgorithm):
        raise ValueError(f"cannot collect in workers: {reason}")
    iteration = 0
    started = time.time()
    log = (
        None
        if monitor_file is None
        else ResultsWriter(str(monitor_file), {"t_start": started, "env_id": "ai2"})
    )
    total_timesteps, callback = model._setup_learn(
        total_timesteps, callback, reset_num_timesteps=False, tb_log_name=type(model).__name__
    )
    try:
        workers.install_policy(PolicyBlueprint.of(model))
        callback.on_training_start(locals(), globals())
        while model.num_timesteps < total_timesteps:
            if not _collect(model, workers, callback, log, started):
                break
            iteration += 1
            model._update_current_progress_remaining(model.num_timesteps, total_timesteps)
            if log_interval is not None and iteration % log_interval == 0:
                model._dump_logs(iteration)
            model.train()
        callback.on_training_end()
    finally:
        if log is not None:
            log.close()


def _collect(
    model: OnPolicyAlgorithm,
    workers: RolloutWorkers,
    callback: BaseCallback,
    log: ResultsWriter | None,
    started: float,
) -> bool:
    """One rollout from the workers into the model's buffer; False when a callback stopped training."""
    model.policy.set_training_mode(False)
    callback.on_rollout_start()
    trajectories = workers.collect(policy_weights(model.policy), model.n_steps)
    for _ in range(model.n_steps):
        model.num_timesteps += workers.num_envs
        if not callback.on_step():
            return False
    _record_episodes(model, trajectories, log, started)
    fill_buffer(model.rollout_buffer, trajectories)
    callback.on_rollout_end()
    return True


def _record_episodes(
    model: OnPolicyAlgorithm, trajectories: Sequence[Trajectory], log: ResultsWriter | None, started: float
) -> None:
    """What `Monitor` records per episode: into SB3's logging window and, if wanted, the monitor file."""
    ep_info_buffer = cast(deque[dict[str, float]], model.ep_info_buffer)
    episodes = sorted((episode for t in trajectories for episode in t.episodes), key=lambda e: e.finished_at)
    for episode in episodes:
        info = {
            "r": round(episode.reward, 6),
            "l": episode.length,
            "t": round(episode.finished_at - started, 6),
        }
        ep_info_buffer.append(info)
        if log is not None:
            log.write_row(info)
