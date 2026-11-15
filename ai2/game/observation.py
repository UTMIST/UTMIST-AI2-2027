from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ai2.game.core.enums import Facing
from ai2.game.core.spaces import ObsHelper

if TYPE_CHECKING:
    from ai2.game.player.player import Player
    from ai2.game.player.states import PlayerObjectState
    from ai2.game.weapons.spawner import PickupSpawner
    from ai2.game.world.moving_platform import MovingPlatform

POSITION_LIMIT = (18, 7)
VELOCITY_LIMIT = (10.0, 10.0)
SPAWNER_SLOTS = 4
DAMAGE_SCALE = 700.0


@dataclass(frozen=True, slots=True)
class ObservationContext:
    """World state a player's observation needs besides the player itself."""

    spawners: Sequence[PickupSpawner]
    moving_platform: MovingPlatform


type SectionReader = Callable[[Player, ObservationContext], Sequence[float]]


@dataclass(frozen=True, slots=True)
class ObsSection:
    """One named slice of a player's observation: its bounds define the space, its reader the values."""

    name: str
    low: tuple[int, ...]
    high: tuple[int, ...]
    read: SectionReader

    @property
    def size(self) -> int:
        return len(self.low)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clamped(x: float, y: float, limit: tuple[float, float]) -> list[float]:
    return [_clamp(x, -limit[0], limit[0]), _clamp(y, -limit[1], limit[1])]


def _position(player: Player, _: ObservationContext) -> list[float]:
    position = player.body.position
    return _clamped(position.x, position.y, POSITION_LIMIT)


def _velocity(player: Player, _: ObservationContext) -> list[float]:
    velocity = player.body.velocity
    return _clamped(velocity.x, velocity.y, VELOCITY_LIMIT)


def _facing(player: Player, _: ObservationContext) -> list[float]:
    return [1.0 if player.facing == Facing.RIGHT else 0.0]


def _grounded(player: Player, _: ObservationContext) -> list[float]:
    return [1.0 if player.is_on_floor() else 0.0]


def _aerial(player: Player, _: ObservationContext) -> list[float]:
    return [0.0 if player.is_on_floor() else 1.0]


def _state_index(player: Player, _: ObservationContext) -> list[float]:
    return [float(player.state.observation_index)]


def _state_value(read: Callable[[PlayerObjectState], float]) -> SectionReader:
    """Reader for a per-state counter, which every state declares (0 where it does not apply)."""

    def section(player: Player, _: ObservationContext) -> list[float]:
        return [float(read(player.state))]

    return section


def _damage(player: Player, _: ObservationContext) -> list[float]:
    return [float(player.damage) / DAMAGE_SCALE]


def _stocks(player: Player, _: ObservationContext) -> list[float]:
    return [float(player.stocks)]


def _held_weapon(player: Player, _: ObservationContext) -> list[float]:
    return [float(player.weapon.observation_index)]


def _spawner_slot(index: int) -> SectionReader:
    """[x, y, weapon type] of the index-th spawner; zeros if absent or without a weapon."""

    def read(_: Player, context: ObservationContext) -> list[float]:
        if index >= len(context.spawners):
            return [0, 0, 0]
        spawner = context.spawners[index]
        if spawner.active_weapon is None:
            return [0, 0, 0]
        x, y = _clamped(spawner.world_pos[0], spawner.world_pos[1], POSITION_LIMIT)
        return [x, y, spawner.observation_code]

    return read


def _platform_position(_: Player, context: ObservationContext) -> list[float]:
    position = context.moving_platform.body.position
    return _clamped(position.x, position.y, POSITION_LIMIT)


def _platform_velocity(_: Player, context: ObservationContext) -> list[float]:
    velocity = context.moving_platform.body.velocity
    return _clamped(velocity.x, velocity.y, VELOCITY_LIMIT)


# Some low and high bounds are off (e.g. positions are unnormalised game units, not [-1, 1]). They are kept
# as they are so existing agents keep working.
PLAYER_SECTIONS: tuple[ObsSection, ...] = (
    # Unnormalised game units: x in [-18, 18], y in [-7, 7]
    ObsSection("pos", (-1, -1), (1, 1), _position),
    # Unnormalised game units: [-10, 10] on both axes
    ObsSection("vel", (-1, -1), (1, 1), _velocity),
    ObsSection("facing", (0,), (1,), _facing),
    ObsSection("grounded", (0,), (1,), _grounded),
    ObsSection("aerial", (0,), (1,), _aerial),
    ObsSection("jumps_left", (0,), (2,), _state_value(lambda state: state.jumps_left)),
    ObsSection("state", (0,), (12,), _state_index),
    ObsSection("recoveries_left", (0,), (1,), _state_value(lambda state: state.recoveries_left)),
    # Frames left in the current dodge: [0, 10]
    ObsSection("dodge_timer", (0,), (1,), _state_value(lambda state: state.dodge_timer)),
    # Frames left in the current stun: [0, 80]
    ObsSection("stun_frames", (0,), (1,), _state_value(lambda state: state.stun_frames)),
    ObsSection("damage", (0,), (1,), _damage),
    ObsSection("stocks", (0,), (3,), _stocks),
    ObsSection("move_type", (0,), (11,), _state_value(lambda state: state.move_type_code)),
    # 0 punch, 1 spear, 2 hammer
    ObsSection("weapon_type", (0,), (2,), _held_weapon),
    # [x, y, weapon type]: 0 no spawner, 1 random, 2 spear, 3 hammer
    *(ObsSection(f"spawner_{i + 1}", (-1, -1, 0), (1, 1, 3), _spawner_slot(i)) for i in range(SPAWNER_SLOTS)),
    # Position and heading of the moving platform
    ObsSection("moving_platform_pos", (-1, -1), (1, 1), _platform_position),
    ObsSection("moving_platform_vel", (-1, -1), (1, 1), _platform_velocity),
)


def build_obs_helper() -> ObsHelper:
    """Sections for the observing player, then for its opponent, in observation order."""
    return ObsHelper.from_sections(
        (f"{prefix}_{section.name}", section.low, section.high)
        for prefix in ("player", "opponent")
        for section in PLAYER_SECTIONS
    )


def player_obs(player: Player, context: ObservationContext) -> list[float]:
    return [value for section in PLAYER_SECTIONS for value in section.read(player, context)]
