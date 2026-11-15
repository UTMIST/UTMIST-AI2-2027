from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from ai2.game.combat.hit_log import HitLog
from ai2.game.combat.power import Power, PowerSpec
from ai2.game.core.keys import Key

if TYPE_CHECKING:
    from ai2.game.combat.combatant import Combatant
    from ai2.game.combat.frame_changes import JsonDict

MOVE_ACTION_KEYS = {"LIGHT": Key.J, "HEAVY": Key.K, "THROW": Key.L}


@dataclass(frozen=True, slots=True)
class Move:
    """Parsed, immutable move: the key that triggers it and its graph of powers."""

    action_key: Key
    initial_power_index: int
    powers: tuple[PowerSpec, ...]

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            action_key=MOVE_ACTION_KEYS[data["move"]["actionKey"]],
            initial_power_index=data["move"]["initialPowerIndex"],
            powers=tuple(PowerSpec.from_json(power) for power in data["powers"]),
        )


class MoveManager:
    """Runs one move for a fighter, one frame per `do_move` call."""

    def __init__(self, caster: Combatant, move: Move) -> None:
        self._caster = caster
        self._move = move
        self._hits = HitLog()
        self._power = self._spawn_power(move.initial_power_index)

    @property
    def current_power(self) -> Power:
        return self._power

    def _spawn_power(self, index: int) -> Power:
        return Power(self._move.powers[index], self._caster, self._hits)

    def do_move(self, is_holding_move_type: bool, direction: float) -> bool:
        holding_move_key = self._caster.is_holding(self._move.action_key)
        done, next_power_index = self._power.do_power(holding_move_key, is_holding_move_type, direction)
        if next_power_index is not None:
            self._power = self._spawn_power(next_power_index)
        return done
