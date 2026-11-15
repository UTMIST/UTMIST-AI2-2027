from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import pygame

from ai2.game.assets import load_image

if TYPE_CHECKING:
    from collections.abc import Sequence

WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)
RED = (255, 0, 0)
DARK_RED = (139, 0, 0)

SCORE_SCALE = 0.11
LIFE_SCALE = SCORE_SCALE * 0.375
MAX_STOCKS = 3
MARGIN = 10
LIFE_ROW_OFFSET = 30
# The team-name box starts this fraction of the score width right of each score image's left edge.
TEAM_BOX_X_FRACTIONS = (0.2, 0.0)
PERCENT_FONT_SIZE = 35
TEAM_FONT_SIZE = 20


class Fighter(Protocol):
    """What the scoreboard shows of a player."""

    @property
    def stocks(self) -> int: ...

    @property
    def damage(self) -> float: ...


def _scaled(relative: str, factor: float) -> pygame.Surface:
    image = load_image(relative)
    return pygame.transform.scale(image, (int(factor * image.get_width()), int(factor * image.get_height())))


def _damage_color(damage: float) -> tuple[int, int, int]:
    if 50 < damage < 100:
        return YELLOW
    if 100 <= damage < 150:
        return ORANGE
    if 150 <= damage < 200:
        return RED
    if damage >= 200:
        return DARK_RED
    return WHITE


class UIHandler:
    """Scoreboard overlay: stock icons, damage percentages and team names for both players."""

    def __init__(self, window_width: int) -> None:
        self._window_width = window_width
        self._score_images = (
            _scaled("ui/player1ui.png", SCORE_SCALE),
            _scaled("ui/player2ui.png", SCORE_SCALE),
        )
        self._life = _scaled("ui/alicon_alive.png", LIFE_SCALE)
        self._death = _scaled("ui/alicon_dead.png", LIFE_SCALE)

        self._score_width, self._score_height = self._score_images[0].get_size()
        self._score_positions = ((MARGIN, -MARGIN), (window_width - self._score_width - MARGIN, -MARGIN))
        self._percent_font = pygame.font.Font(None, PERCENT_FONT_SIZE)
        self._team_font = pygame.font.Font(None, TEAM_FONT_SIZE)

    def render(self, canvas: pygame.Surface, players: Sequence[Fighter], team_names: tuple[str, str]) -> None:
        for image, position in zip(self._score_images, self._score_positions, strict=True):
            canvas.blit(image, position)

        spacing = self._score_width / 3
        for i, player in enumerate(players):
            side_offset = i * (self._window_width - 1.2 * self._score_width)
            for j in range(player.stocks):
                canvas.blit(
                    self._life,
                    (MARGIN + j * spacing + side_offset, self._score_height - LIFE_ROW_OFFSET),
                )
            for j in range(MAX_STOCKS - player.stocks):
                canvas.blit(
                    self._death,
                    (MARGIN + 2 * spacing - j * spacing + side_offset, self._score_height - LIFE_ROW_OFFSET),
                )

        self._draw_percentages(canvas, players)
        self._draw_team_names(canvas, team_names)

    def _draw_team_names(self, canvas: pygame.Surface, team_names: tuple[str, str]) -> None:
        for (left, top), x_fraction, name in zip(
            self._score_positions, TEAM_BOX_X_FRACTIONS, team_names, strict=True
        ):
            rect = pygame.Rect(
                left + x_fraction * self._score_width,
                top + 0.75 * self._score_height,
                0.8 * self._score_width,
                0.2 * self._score_height,
            )
            text_surface = self._fit_text(name, rect.width)
            pygame.draw.rect(canvas, RED, rect, 2)
            canvas.blit(text_surface, text_surface.get_rect(center=rect.center))

    def _fit_text(self, text: str, max_width: float) -> pygame.Surface:
        """Render ``text``, truncating with an ellipsis until it fits."""
        surface = self._team_font.render(text, True, WHITE)
        while surface.get_width() > max_width and text:
            text = text[:-1]
            surface = self._team_font.render(text + "...", True, WHITE)
        return surface

    def _draw_percentages(self, canvas: pygame.Surface, players: Sequence[Fighter]) -> None:
        for i, player in enumerate(players):
            percentage = player.damage * 5 / 7  # game damage units to displayed percent
            text_surface = self._percent_font.render(f"{percentage:.1f}%", True, _damage_color(player.damage))
            center = (
                self._score_width + i * (self._window_width - 2 * self._score_width),
                self._score_height * 1.5 / 4,
            )
            canvas.blit(text_surface, text_surface.get_rect(center=center))
