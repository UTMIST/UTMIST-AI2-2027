from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import pymunk

    from ai2.game.combat.hitbox import Hitbox
    from ai2.game.core.enums import Facing
    from ai2.game.core.keys import Key
    from ai2.game.physics.capsule import CapsuleCollider


class Combatant(Protocol):
    """What combat needs from a fighter: its physics body, hurtbox, damage and input."""

    @property
    def body(self) -> pymunk.Body: ...

    @property
    def facing(self) -> Facing: ...

    @property
    def damage(self) -> float: ...

    @property
    def hurtbox_collider(self) -> CapsuleCollider: ...

    @property
    def move_speed(self) -> float: ...

    @property
    def in_air_ease(self) -> float: ...

    @property
    def opponent(self) -> Combatant: ...

    def is_vulnerable(self) -> bool: ...

    def is_holding(self, key: Key) -> bool: ...

    def apply_damage(self, amount: float, stun_frames: int, knockback: tuple[float, float]) -> None: ...

    def set_position_target_vel(self, vel: tuple[float, float]) -> None: ...

    def show_hitboxes(self, hitboxes: Sequence[Hitbox]) -> None: ...

    def clear_hitboxes_to_draw(self) -> None: ...
