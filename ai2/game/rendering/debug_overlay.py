from __future__ import annotations

from collections.abc import Mapping, Sequence

import pygame

WHITE = (255, 255, 255)


class DebugOverlay:
    """Frame counter, per-player state transitions and reward log drawn over the canvas."""

    def draw(self, canvas: pygame.Surface, steps: int, logs: Sequence[Mapping[str, object]]) -> None:
        width, height = canvas.get_size()
        large_font = pygame.font.Font(None, 30)
        small_font = pygame.font.Font(None, 20)

        self._draw_centered(canvas, large_font, f"Time: {steps}", (width // 2, 30))
        self._draw_centered(
            canvas,
            small_font,
            f"P1: {logs[0].get('transition', '')}, P2: {logs[1].get('transition', '')}",
            (width // 2, 50),
        )
        self._draw_centered(
            canvas,
            small_font,
            f"P1: {logs[0].get('move_type', '')}, P2: {logs[1].get('move_type', '')}",
            (width // 2, 70),
        )
        for index, y in enumerate((height - 40, height - 20)):
            log = logs[index]
            text = f"P{index + 1} Total Reward: {log.get('total_reward', '')}, Reward {log.get('reward', '')}"
            self._draw_left_aligned(canvas, small_font, text, y)

    @staticmethod
    def _draw_centered(
        canvas: pygame.Surface, font: pygame.font.Font, text: str, center: tuple[int, int]
    ) -> None:
        surface = font.render(text, True, WHITE)
        canvas.blit(surface, surface.get_rect(center=center))

    @staticmethod
    def _draw_left_aligned(canvas: pygame.Surface, font: pygame.font.Font, text: str, y: int) -> None:
        surface = font.render(text, True, WHITE)
        rect = surface.get_rect(center=(0, y))
        rect.left = 0
        canvas.blit(surface, rect)
