from __future__ import annotations

from typing import Literal

import numpy as np
import pygame

from ai2.game.core.keys import PRESS_THRESHOLD, Key

PANEL_BACKGROUND = (50, 50, 50)
WHITE = (255, 255, 255)
PRESSED_COLOR = (255, 0, 0)
PANEL_TOP_FRACTION = 0.2

KEY_ROWS: tuple[tuple[Key, ...], ...] = (
    (Key.W, Key.A, Key.S, Key.D),
    (Key.SPACE,),
    (Key.G, Key.H, Key.J, Key.K, Key.L),
)


class KeyIconPanel:
    """Overlay showing which action keys a player is currently pressing."""

    def __init__(
        self,
        side: Literal["left", "right"],
        edge_percentage: float,
        width_percentage: float,
        height_percentage: float,
        font_size: int = 12,
    ) -> None:
        """``edge_percentage`` is the screen-width fraction where the panel's left (or right) edge sits."""
        self._side = side
        self._edge_percentage = edge_percentage
        self._width_percentage = width_percentage
        self._height_percentage = height_percentage
        self._font = pygame.font.Font(None, font_size)

    def draw(self, canvas: pygame.Surface, input_vector: np.ndarray) -> None:
        screen_width, screen_height = canvas.get_size()

        panel_width = screen_width * self._width_percentage
        panel_height = screen_height * self._height_percentage
        x = screen_width * self._edge_percentage
        if self._side == "right":
            x -= panel_width
        panel_rect = pygame.Rect(
            int(x), int(screen_height * PANEL_TOP_FRACTION), int(panel_width), int(panel_height)
        )
        pygame.draw.rect(canvas, PANEL_BACKGROUND, panel_rect)
        pygame.draw.rect(canvas, WHITE, panel_rect, 2)

        row_height = panel_rect.height / len(KEY_ROWS)
        for row_index, row in enumerate(KEY_ROWS):
            cell_width = panel_rect.width / len(row)
            for column, key in enumerate(row):
                cell = pygame.Rect(
                    panel_rect.x + column * cell_width,
                    panel_rect.y + row_index * row_height,
                    cell_width,
                    row_height,
                )
                pressed = input_vector[key.action_index] > PRESS_THRESHOLD
                self._draw_key_icon(canvas, cell.inflate(-2, -2), key.name.capitalize(), pressed)

    def _draw_key_icon(self, canvas: pygame.Surface, rect: pygame.Rect, label: str, pressed: bool) -> None:
        color = PRESSED_COLOR if pressed else WHITE
        pygame.draw.rect(canvas, color, rect, 1)
        text_surface = self._font.render(label, True, color)
        canvas.blit(text_surface, text_surface.get_rect(center=rect.center))
