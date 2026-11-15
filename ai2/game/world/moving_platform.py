from __future__ import annotations

import math
from typing import TYPE_CHECKING, override

import pymunk

from ai2.game.assets import load_image
from ai2.game.constants import PLATFORM
from ai2.game.rendering.sprites import draw_image
from ai2.game.world.game_object import GameObject

if TYPE_CHECKING:
    import pygame

    from ai2.game.rendering.camera import Camera

type Point = tuple[float, float]

ARRIVAL_DISTANCE = 0.1
MIN_SEGMENT_LENGTH = 0.05
PEAK_SPEED = 1.0
MIN_SPEED = 0.03


class MovingPlatform(GameObject):
    """Kinematic one-way platform that shuttles between its two waypoints."""

    def __init__(
        self,
        space: pymunk.Space,
        *,
        platform_id: int,
        x: float,
        y: float,
        width: float,
        height: float,
        waypoints: tuple[Point, Point],
    ) -> None:
        self._body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self._body.position = (x, y)
        self._shape = pymunk.Poly.create_box(self._body, (width, height * 0.1 + 0.1))
        self._shape.friction = 0.9
        self._shape.collision_type = PLATFORM + platform_id
        space.add(self._shape, self._body)
        self._width = width

        self._waypoint1, self._waypoint2 = waypoints
        self._moving_to_w2 = True

    @property
    def body(self) -> pymunk.Body:
        return self._body

    @property
    def shape(self) -> pymunk.Poly:
        return self._shape

    def render(self, canvas: pygame.Surface, camera: Camera) -> None:
        draw_image(
            canvas,
            load_image("map/platform.png"),
            (self._body.position.x, self._body.position.y),
            self._width,
            camera,
        )

    @override
    def physics_process(self) -> None:
        """Move between waypoints with a sine speed profile (slow at the ends, fastest mid-way)."""
        current = self._body.position
        target = self._waypoint2 if self._moving_to_w2 else self._waypoint1

        dx = target[0] - current[0]
        dy = target[1] - current[1]
        dist = math.sqrt(dx * dx + dy * dy)

        if dist < ARRIVAL_DISTANCE:
            self._body.velocity = (0, 0)
            self._moving_to_w2 = not self._moving_to_w2
            return

        dir_x = dx / dist
        dir_y = dy / dist

        seg_x = self._waypoint2[0] - self._waypoint1[0]
        seg_y = self._waypoint2[1] - self._waypoint1[1]
        seg_len = max(math.sqrt(seg_x * seg_x + seg_y * seg_y), MIN_SEGMENT_LENGTH)

        # Fraction of the segment covered so far, clamped to [0, 1].
        rel_x = current[0] - self._waypoint1[0]
        rel_y = current[1] - self._waypoint1[1]
        progress = (rel_x * seg_x + rel_y * seg_y) / (seg_len * seg_len)
        progress = max(0.0, min(1.0, progress))

        speed = PEAK_SPEED * math.sin(progress * math.pi) + MIN_SPEED
        self._body.velocity = (dir_x * speed, dir_y * speed)
