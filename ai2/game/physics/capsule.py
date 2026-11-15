from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from ai2.game.constants import BRAWL_TO_UNITS

if TYPE_CHECKING:
    from collections.abc import Sequence


def move_data_to_world(x: float, y: float) -> tuple[float, float]:
    """Convert a move-data offset or size (hitbox units) to world units."""
    return (x * 2 * BRAWL_TO_UNITS, y * 2 * BRAWL_TO_UNITS)


def _circles_overlap(
    center1: pygame.Vector2, radius1: float, center2: pygame.Vector2, radius2: float
) -> bool:
    return center1.distance_to(center2) < (radius1 + radius2)


def _circle_overlaps_rect(center: pygame.Vector2, radius: float, rect: pygame.Rect | None) -> bool:
    if rect is None:
        return False
    closest_x = max(rect.left, min(center.x, rect.right))
    closest_y = max(rect.top, min(center.y, rect.bottom))
    return center.distance_to(pygame.Vector2(closest_x, closest_y)) < radius


class CapsuleCollider:
    """Stadium shape (rectangle with semicircular caps); a circle when width equals height."""

    center: pygame.Vector2
    _rect: pygame.Rect | None
    _cap1: pygame.Vector2
    _cap2: pygame.Vector2

    def __init__(self, center: Sequence[float], width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.radius = min(width, height) / 2
        self.is_circle = width == height
        self.move_to(center)

    def __str__(self) -> str:
        return f"CapsuleCollider(center={self.center}, width={self.width}, height={self.height})"

    def move_to(self, center: Sequence[float]) -> None:
        """Recentre the collider and recompute its geometry."""
        self.center = pygame.Vector2(center)
        width, height = self.width, self.height
        if self.is_circle:
            self._rect = None
            self._cap1 = self.center
            self._cap2 = self.center
        elif width < height:
            # pygame.Rect truncates world coordinates to integers; hit detection relies on it.
            self._rect = pygame.Rect(
                self.center.x - width / 2,
                self.center.y - (height / 2 - self.radius),
                width,
                height - 2 * self.radius,
            )
            self._cap1 = pygame.Vector2(self.center.x, self.center.y - (height / 2 - self.radius))
            self._cap2 = pygame.Vector2(self.center.x, self.center.y + (height / 2 - self.radius))
        else:
            self._rect = pygame.Rect(
                self.center.x - (width / 2 - self.radius),
                self.center.y - height / 2,
                width - 2 * self.radius,
                height,
            )
            self._cap1 = pygame.Vector2(self.center.x - (width / 2 - self.radius), self.center.y)
            self._cap2 = pygame.Vector2(self.center.x + (width / 2 - self.radius), self.center.y)

    def _caps(self) -> tuple[pygame.Vector2, ...]:
        return (self._cap1,) if self.is_circle else (self._cap1, self._cap2)

    def intersects(self, other: CapsuleCollider) -> bool:
        if any(
            _circles_overlap(mine, self.radius, theirs, other.radius)
            for mine in self._caps()
            for theirs in other._caps()
        ):
            return True
        if self._rect is not None and other._rect is not None and self._rect.colliderect(other._rect):
            return True
        return any(_circle_overlaps_rect(cap, self.radius, other._rect) for cap in self._caps()) or any(
            _circle_overlaps_rect(cap, other.radius, self._rect) for cap in other._caps()
        )
