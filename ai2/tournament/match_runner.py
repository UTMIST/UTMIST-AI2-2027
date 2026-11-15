from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ai2.agents import Agent
from ai2.game import FPS, CameraResolution, MatchStats
from ai2.match import run_match


@dataclass(frozen=True)
class MatchSpec:
    """How a match is played: its length, whether and where it is recorded, and its overlay names."""

    seconds: int
    video_path: Path | None = None
    names: tuple[str, str] = ("Agent 1", "Agent 2")
    seed: int | None = None
    resolution: CameraResolution = CameraResolution.LOW


type MatchPlayer = Callable[[Agent, Agent, MatchSpec], MatchStats]


def play_match(agent_1: Agent, agent_2: Agent, spec: MatchSpec) -> MatchStats:
    """The real `MatchPlayer`: a headless engine match, recorded when the spec has a video path."""
    return run_match(
        agent_1,
        agent_2,
        max_timesteps=FPS * spec.seconds,
        video_path=spec.video_path,
        agent_names=spec.names,
        resolution=spec.resolution,
        seed=spec.seed,
    )
