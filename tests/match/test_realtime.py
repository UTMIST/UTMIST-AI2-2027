import numpy as np
import pygame
import pytest

from ai2.agents import Agent, ConstantAgent, UserInputAgent
from ai2.game import Result
from ai2.match import run_real_time_match


def test_real_time_match_runs_headless_and_reports_game_time() -> None:
    stats = run_real_time_match(UserInputAgent(), ConstantAgent(), max_timesteps=6)

    assert stats.match_time == 6 / 30
    assert stats.player1_result is Result.DRAW
    assert not pygame.get_init()


def test_match_runs_without_music_when_no_audio_device_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_device() -> None:
        raise pygame.error("dsp: No such audio device")

    monkeypatch.setattr(pygame.mixer, "init", no_device)

    stats = run_real_time_match(UserInputAgent(), ConstantAgent(), max_timesteps=6)

    assert stats.match_time == 6 / 30


def test_pygame_is_shut_down_when_an_agent_raises() -> None:
    class Crashing(Agent):
        def predict(self, obs: np.ndarray) -> np.ndarray:
            raise RuntimeError("agent crashed")

    with pytest.raises(RuntimeError, match="agent crashed"):
        run_real_time_match(Crashing(), ConstantAgent(), max_timesteps=6)

    assert not pygame.get_init()
