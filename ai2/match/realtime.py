"""Interactive match rendered in a pygame window, for a human against an agent."""

import contextlib
import logging

import pygame

from ai2.agents import Agent
from ai2.game import FPS, RESOLUTION_SIZES, SOUNDTRACK_PATH, CameraResolution, MatchStats, WarehouseBrawl
from ai2.match.loop import play_episode
from ai2.match.stats import collect_match_stats

MUSIC_VOLUME = 0.2

logger = logging.getLogger(__name__)


def _play_soundtrack() -> None:
    # Gymnasium sets SDL_AUDIODRIVER=dsp on Linux at import, a device most machines do not have.
    try:
        pygame.mixer.init()
    except pygame.error as error:
        logger.warning("Playing without music: %s", error)
        return
    pygame.mixer.music.load(SOUNDTRACK_PATH)
    pygame.mixer.music.play(-1)
    pygame.mixer.music.set_volume(MUSIC_VOLUME)


def run_real_time_match(
    agent_1: Agent,
    agent_2: Agent,
    max_timesteps: int = FPS * 90,
    resolution: CameraResolution = CameraResolution.LOW,
) -> MatchStats:
    """Show the match in a window at game speed until it ends, `max_timesteps` pass or the window closes."""
    with contextlib.ExitStack() as stack:
        pygame.init()
        stack.callback(pygame.quit)
        _play_soundtrack()

        screen = pygame.display.set_mode(RESOLUTION_SIZES[resolution][::-1])
        pygame.display.set_caption("AI Squared - Player vs AI Demo")
        clock = pygame.time.Clock()
        env = WarehouseBrawl(resolution=resolution)
        stack.callback(env.close)

        def on_step() -> bool:
            keep_playing = not any(event.type == pygame.QUIT for event in pygame.event.get())
            screen.blit(pygame.surfarray.make_surface(env.render()), (0, 0))
            pygame.display.flip()
            clock.tick(FPS)
            return keep_playing

        play_episode(env, agent_1, agent_2, max_timesteps, on_step)
        return collect_match_stats(env, match_time=env.steps / FPS)
