from collections.abc import Mapping
from dataclasses import dataclass

from ai2.game.core.enums import WeaponType


@dataclass(frozen=True, slots=True)
class PickupLook:
    """How a weapon appears on the stage and in the spawner observation."""

    vfx_folder: str
    sprite_size: tuple[int, int]
    sprite_color: tuple[int, int, int]
    observation_code: int


PICKUP_LOOKS: Mapping[WeaponType, PickupLook] = {
    WeaponType.SPEAR: PickupLook("vfx/spear", (40, 16), (255, 0, 0), 2),
    WeaponType.HAMMER: PickupLook("vfx/hammer", (40, 16), (255, 0, 0), 3),
}
PICKUP_WEAPONS: tuple[WeaponType, ...] = (WeaponType.SPEAR, WeaponType.HAMMER)
