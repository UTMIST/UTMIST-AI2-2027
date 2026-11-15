from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from ai2.game.weapons.specs import PICKUP_LOOKS, PickupLook
from ai2.game.weapons.weapon import Weapon

if TYPE_CHECKING:
    import pymunk

    from ai2.game.core.enums import WeaponType


class WeaponPool:
    """Factory that recycles deactivated weapons instead of rebuilding them."""

    def __init__(self, space: pymunk.Space, pixels_per_unit: float) -> None:
        self._space = space
        self._pixels_per_unit = pixels_per_unit
        self._idle: list[Weapon] = []
        self._images = {weapon: self._make_image(look) for weapon, look in PICKUP_LOOKS.items()}

    @staticmethod
    def _make_image(look: PickupLook) -> pygame.Surface:
        image = pygame.Surface(look.sprite_size, pygame.SRCALPHA)
        image.fill(look.sprite_color)
        return image

    def get_weapon(self, weapon_type: WeaponType) -> Weapon:
        for index, weapon in enumerate(self._idle):
            if weapon.weapon_type == weapon_type:
                return self._idle.pop(index)
        return Weapon(self._space, self._pixels_per_unit, weapon_type, self._images[weapon_type])

    def return_weapon(self, weapon: Weapon) -> None:
        weapon.deactivate()
        self._idle.append(weapon)
