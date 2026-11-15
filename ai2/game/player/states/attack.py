from __future__ import annotations

import random
from collections.abc import Mapping
from typing import TYPE_CHECKING, override

from ai2.game.combat.move_manager import MoveManager
from ai2.game.core.enums import Facing, MoveType
from ai2.game.player.animation_tables import Phased, Seeded
from ai2.game.player.states.base import PlayerObjectState
from ai2.game.player.states.ground import GroundState

if TYPE_CHECKING:
    from ai2.game.player.animation_tables import AttackAnimation
    from ai2.game.player.player import Player


class AttackState(PlayerObjectState):
    """Playing a move; the move manager decides when it is over."""

    observation_index = 8
    controllable = False

    _move_manager: MoveManager

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._move_type = MoveType.NONE
        self._seed = 0

    @override
    def carried_jumps_left(self) -> int | None:
        return self._jumps_left

    @property
    def move_type(self) -> MoveType:
        return self._move_type

    def give_move(self, move_type: MoveType) -> None:
        self._move_type = move_type
        self._move_manager = MoveManager(self._player, self._player.move_for(move_type))

    @property
    @override
    def move_type_code(self) -> int:
        return int(self._move_type)

    @override
    def enter(self) -> None:
        player = self._player
        if not player.input.no_horizontal:
            player.face(Facing.from_direction(player.input.raw_horizontal))
        self._seed = random.randint(1, 12)

    @override
    def exit(self) -> None:
        self._player.clear_hitboxes_to_draw()

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        player = self._player
        is_holding_move_type = self._move_type == player.get_move()
        done = self._move_manager.do_move(is_holding_move_type, player.input.raw_horizontal)
        if not done:
            return None

        player.clear_hitboxes_to_draw()
        if player.is_on_floor():
            return GroundState.get_ground_state(player)
        in_air = player.states.in_air
        in_air.set_jumps(0, self._jumps_left, self._recoveries_left)
        return in_air

    @override
    def animations(self) -> tuple[str | None, str | None]:
        body_animation, attack_animation = self._player.attack_anims[self._move_type]
        return body_animation, self._resolve_attack_animation(attack_animation)

    def _resolve_attack_animation(self, animation: AttackAnimation) -> str:
        power = self._move_manager.current_power
        if isinstance(animation, Mapping):
            animation = animation[power.power_id]
        match animation:
            case str():
                return animation
            case Phased(startup, active):
                return startup if power.in_startup else active
            case Seeded(options):
                return options[self._seed % len(options)]
