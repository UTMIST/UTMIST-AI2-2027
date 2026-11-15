from __future__ import annotations

from typing import TYPE_CHECKING

import pymunk

from ai2.game.assets import load_image
from ai2.game.constants import ALL_CATS, GROUND, GROUND_CAT
from ai2.game.rendering.sprites import draw_image
from ai2.game.world.game_object import GameObject

if TYPE_CHECKING:
    import pygame

    from ai2.game.rendering.camera import Camera

SURFACE_DEPTH = 0.15  # the collision slab's top sits this far above the body origin
SLAB_BOTTOM = 4.0
IMAGE_WIDTH_SCALE = 3.2
IMAGE_Y_OFFSET = 2.03 - 0.8


class Ground(GameObject):
    """The static, solid stage floor."""

    def __init__(
        self,
        space: pymunk.Space,
        x: float,
        y: float,
        width_ground: float,
    ) -> None:
        self._body = pymunk.Body(body_type=pymunk.Body.STATIC)
        self._body.position = (x, y)
        self._width = width_ground

        verts = [
            (-width_ground / 4, -SURFACE_DEPTH),
            (width_ground / 4, -SURFACE_DEPTH),
            (width_ground / 4, SLAB_BOTTOM),
            (-width_ground / 4, SLAB_BOTTOM),
        ]
        self._shape = pymunk.Poly(self._body, verts)
        self._shape.collision_type = GROUND
        self._shape.friction = 0.7
        self._shape.filter = pymunk.ShapeFilter(categories=GROUND_CAT, mask=ALL_CATS)
        space.add(self._shape, self._body)

    @property
    def body(self) -> pymunk.Body:
        return self._body

    @property
    def shape(self) -> pymunk.Poly:
        return self._shape

    def render(self, canvas: pygame.Surface, camera: Camera) -> None:
        position = self._body.position
        draw_image(
            canvas,
            load_image("map/stage.png"),
            (position.x, position.y - IMAGE_Y_OFFSET),
            self._width * IMAGE_WIDTH_SCALE,
            camera,
        )
