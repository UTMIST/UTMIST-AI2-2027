from collections.abc import Mapping
from dataclasses import dataclass

import pymunk

from ai2.game.combat.attack_library import MoveTable
from ai2.game.core.enums import WeaponType
from ai2.game.core.signal import AgentSignal
from ai2.game.player.tuning import PlayerTuning
from ai2.game.world.ground import Ground
from ai2.game.world.moving_platform import MovingPlatform


@dataclass(frozen=True, slots=True)
class PlayerWorld:
    """What both players share: the space and stage they stand on, their moves and the events they raise."""

    space: pymunk.Space
    tuning: PlayerTuning
    grounds: tuple[Ground, ...]
    moving_platform: MovingPlatform
    move_tables: Mapping[WeaponType, MoveTable]
    knockout: AgentSignal
    hit_during_stun: AgentSignal
