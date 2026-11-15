"""Headless match between two agents, optionally recorded to video."""

import contextlib
import logging
from collections.abc import Callable
from pathlib import Path

from ai2.agents import Agent
from ai2.game import FPS, CameraResolution, MatchStats, WarehouseBrawl
from ai2.match.loop import play_episode
from ai2.match.stats import collect_match_stats
from ai2.match.video import VideoRecorder
from ai2.training import RewardManager

logger = logging.getLogger(__name__)

DEFAULT_MAX_TIMESTEPS = FPS * 180


def run_match(
    agent_1: Agent | Callable[[], Agent],
    agent_2: Agent | Callable[[], Agent],
    *,
    max_timesteps: int = DEFAULT_MAX_TIMESTEPS,
    video_path: Path | str | None = None,
    agent_names: tuple[str, str] = ("agent_1", "agent_2"),
    resolution: CameraResolution = CameraResolution.LOW,
    reward_manager: RewardManager | None = None,
    seed: int | None = None,
) -> MatchStats:
    """Play up to `max_timesteps` frames; agents may be instances or zero-argument factories.

    With a `reward_manager`, per-step rewards are computed so they show in the video overlay.
    `seed` seeds the global `random` module the engine draws from, so the same agents and seed replay
    the same match; randomness inside an agent (sampling policies) is not covered.
    """
    env = WarehouseBrawl(resolution=resolution, max_timesteps=max_timesteps, agent_names=agent_names)
    with contextlib.ExitStack() as stack:
        stack.callback(env.close)
        recorder = stack.enter_context(VideoRecorder(video_path)) if video_path is not None else None
        if reward_manager is not None:
            reward_manager.reset()
            reward_manager.subscribe_signals(env)

        def on_step() -> bool:
            if reward_manager is not None:
                reward_manager.process(env)
            if recorder is not None:
                recorder.write_frame(env.render())
            return True

        logger.info("Running match (video: %s)", video_path)
        play_episode(env, agent_1, agent_2, max_timesteps, on_step, seed=seed)
        return collect_match_stats(env, match_time=env.steps / env.fps)
