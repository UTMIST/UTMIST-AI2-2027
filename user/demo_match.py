"""Record your agent against `BasedAgent` to `demo_match.mp4`: `uv run python -m user.demo_match`."""

from ai2.agents import BasedAgent
from ai2.game import FPS, CameraResolution
from ai2.match import run_match
from user.my_agent import SubmittedAgent

MATCH_SECONDS = 90

if __name__ == "__main__":
    run_match(
        agent_1=SubmittedAgent(),  # pass file_path="..." here to load a specific checkpoint
        agent_2=BasedAgent(),
        max_timesteps=FPS * MATCH_SECONDS,
        resolution=CameraResolution.LOW,
        video_path="demo_match.mp4",
    )
