"""Play against your agent in a window: `uv run python -m user.pvp_match`."""

from ai2.agents import UserInputAgent
from ai2.game import CameraResolution
from ai2.match import run_real_time_match
from user.my_agent import SubmittedAgent

if __name__ == "__main__":
    run_real_time_match(
        agent_1=UserInputAgent(),
        agent_2=SubmittedAgent(),  # pass file_path="..." here to load a specific model
        resolution=CameraResolution.LOW,
    )
