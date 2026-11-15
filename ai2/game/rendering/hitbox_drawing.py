from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pygame
import pygame.gfxdraw

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ai2.game.rendering.camera import Camera

Color = tuple[int, int, int]

HITBOX_COLOR: Color = (255, 0, 0)
OUTLINE_WIDTH = 2
MIN_ARC_POINTS = 2
MAX_ARC_POINTS = 30


def draw_arc(
    surface: pygame.Surface,
    center: tuple[float, float],
    radius: float,
    *,
    thickness: float,
    start: float,
    stop: float,
    color: Color,
) -> None:
    """Fill the ring sector of width ``thickness`` inside ``radius`` between two angles (radians)."""
    x, y = center
    points_outer: list[list[int]] = []
    points_inner: list[list[int]] = []
    n = min(max(round(radius * abs(stop - start)), MIN_ARC_POINTS), MAX_ARC_POINTS)
    for i in range(n):
        delta = i / (n - 1)
        phi0 = start + (stop - start) * delta
        points_outer.append([round(x + radius * math.cos(phi0)), round(y + radius * math.sin(phi0))])
        phi1 = stop + (start - stop) * delta
        points_inner.append(
            [
                round(x + (radius - thickness) * math.cos(phi1)),
                round(y + (radius - thickness) * math.sin(phi1)),
            ]
        )
    points = points_outer + points_inner
    pygame.gfxdraw.aapolygon(surface, points, color)
    pygame.gfxdraw.filled_polygon(surface, points, color)


def draw_capsule_outline(
    canvas: pygame.Surface,
    camera: Camera,
    center: Sequence[float],
    size: tuple[float, float],
    color: Color = HITBOX_COLOR,
) -> None:
    """Outline a capsule of `size` (width, height) centred on `center`, both in world units."""
    scale = camera.pixels_per_unit
    pixel_size = (size[0] * scale, size[1] * scale)
    screen_x, screen_y = camera.to_screen(center)

    rect = pygame.Rect(
        screen_x - pixel_size[0] // 2, screen_y - pixel_size[1] // 2, pixel_size[0], pixel_size[1]
    )

    if size[0] < size[1]:
        _draw_vertical(canvas, color, rect, (screen_x, screen_y), pixel_size)
    elif size[0] == size[1]:
        pygame.draw.circle(canvas, color, (rect.centerx, rect.centery), pixel_size[0] // 2, OUTLINE_WIDTH)
    else:
        _draw_horizontal(canvas, color, rect, (screen_x, screen_y), pixel_size)


def _draw_vertical(
    canvas: pygame.Surface,
    color: Color,
    rect: pygame.Rect,
    center: tuple[float, float],
    size: tuple[float, float],
) -> None:
    x, y = center
    radius = size[0] // 2
    cap_offset = size[1] // 2 - radius
    draw_arc(
        canvas,
        (x, y - cap_offset),
        radius,
        thickness=OUTLINE_WIDTH,
        start=math.pi,
        stop=2 * math.pi,
        color=color,
    )
    draw_arc(canvas, (x, y + cap_offset), radius, thickness=OUTLINE_WIDTH, start=0, stop=math.pi, color=color)
    pygame.draw.line(
        canvas, color, (rect.left, rect.top + radius), (rect.left, rect.bottom - radius), OUTLINE_WIDTH
    )
    pygame.draw.line(
        canvas,
        color,
        (rect.right - OUTLINE_WIDTH, rect.top + radius),
        (rect.right - OUTLINE_WIDTH, rect.bottom - radius),
        OUTLINE_WIDTH,
    )


def _draw_horizontal(
    canvas: pygame.Surface,
    color: Color,
    rect: pygame.Rect,
    center: tuple[float, float],
    size: tuple[float, float],
) -> None:
    x, y = center
    radius = size[1] // 2
    cap_offset = size[0] // 2 - radius
    draw_arc(
        canvas,
        (x + cap_offset, y),
        radius,
        thickness=OUTLINE_WIDTH,
        start=1.5 * math.pi,
        stop=2.5 * math.pi,
        color=color,
    )
    draw_arc(
        canvas,
        (x - cap_offset, y),
        radius,
        thickness=OUTLINE_WIDTH,
        start=0.5 * math.pi,
        stop=1.5 * math.pi,
        color=color,
    )
    pygame.draw.line(
        canvas, color, (rect.left + radius, rect.top), (rect.right - radius, rect.top), OUTLINE_WIDTH
    )
    pygame.draw.line(
        canvas,
        color,
        (rect.left + radius, rect.bottom - OUTLINE_WIDTH),
        (rect.right - radius, rect.bottom - OUTLINE_WIDTH),
        OUTLINE_WIDTH,
    )
