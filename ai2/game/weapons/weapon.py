from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, override

import pymunk

from ai2.game.assets import asset_path
from ai2.game.constants import GROUND_CAT, WEAPON_CAT
from ai2.game.core.enums import WeaponType
from ai2.game.weapons.specs import PICKUP_LOOKS
from ai2.game.weapons.vfx import SpawnerVFX
from ai2.game.world.game_object import GameObject

if TYPE_CHECKING:
    import pygame

WEAPON_COLLISION_TYPE = 5
WEAPON_MASS = 100
# Huge moment keeps the weapon upright.
WEAPON_MOMENT = 1e9
WEAPON_FRICTION = 100000000000
HITBOX_HEIGHT_PADDING = 0.5


class Weapon(GameObject):
    """A pickup lying on the stage; falls under gravity onto the ground."""

    def __init__(
        self, space: pymunk.Space, pixels_per_unit: float, weapon_type: WeaponType, image: pygame.Surface
    ) -> None:
        self._space = space
        self._pixels_per_unit = pixels_per_unit
        self._weapon_type = weapon_type
        self._image = image
        self._world_pos = (0.0, 0.0)
        self._active = False
        self._spawn_frame = 0
        self._vfx: SpawnerVFX | None = None
        self._body: pymunk.Body | None = None
        self._shape: pymunk.Poly | None = None

    @property
    def weapon_type(self) -> WeaponType:
        return self._weapon_type

    @property
    def active(self) -> bool:
        return self._active

    @property
    def world_pos(self) -> tuple[float, float]:
        return self._world_pos

    @property
    def size(self) -> tuple[float, float]:
        """Width and height in world units. These follow the camera resolution, as in the original game."""
        return (
            self._image.get_width() / self._pixels_per_unit,
            self._image.get_height() / self._pixels_per_unit,
        )

    def get_vfx(self) -> SpawnerVFX:
        if self._vfx is None:
            self._vfx = SpawnerVFX(
                world_pos=self._world_pos,
                animation_folder=asset_path(PICKUP_LOOKS[self._weapon_type].vfx_folder),
                scale=1.0,
                flipped=False,
            )
        return self._vfx

    def activate(self, world_pos: Sequence[float], current_frame: int) -> None:
        self._active = True
        self._world_pos = (float(world_pos[0]), float(world_pos[1]))
        self._spawn_frame = current_frame

        if self._body is None:
            self._body = self._create_body()
        self._body.position = self._world_pos
        self._body.velocity = (0, 0)

    def deactivate(self) -> None:
        self._active = False
        if self._body is not None and self._shape is not None:
            self._space.remove(self._body, self._shape)
        self._body = self._shape = None

    def frames_alive(self, current_frame: int) -> int:
        return current_frame - self._spawn_frame

    @override
    def physics_process(self) -> None:
        if self._body is not None:
            self._world_pos = (float(self._body.position.x), float(self._body.position.y))

    def _create_body(self) -> pymunk.Body:
        """Pymunk body/shape sized to the sprite, in world units."""
        width, height = self.size

        shape = pymunk.Poly.create_box(None, (width, height + HITBOX_HEIGHT_PADDING))
        body = pymunk.Body(mass=WEAPON_MASS, moment=WEAPON_MOMENT)
        shape.body = body
        body.position = self._world_pos
        shape.friction = WEAPON_FRICTION
        shape.elasticity = 1
        shape.collision_type = WEAPON_COLLISION_TYPE

        self._space.add(body, shape)
        shape.filter = pymunk.ShapeFilter(categories=WEAPON_CAT, mask=GROUND_CAT)
        self._body, self._shape = body, shape
        return body
