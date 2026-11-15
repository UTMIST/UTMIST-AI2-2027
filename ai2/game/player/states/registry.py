from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, get_type_hints

from ai2.game.player.states.air import AirTurnaroundState, DodgeState, InAirState, StunState, TauntState
from ai2.game.player.states.attack import AttackState
from ai2.game.player.states.ground import (
    BackDashState,
    DashState,
    KOState,
    SprintingState,
    StandingState,
    TurnaroundState,
    WalkingState,
)

if TYPE_CHECKING:
    from ai2.game.player.player import Player


@dataclass(frozen=True, slots=True)
class PlayerStates:
    """One instance of every state, owned by a player; field names are the lookup keys."""

    walking: WalkingState
    standing: StandingState
    turnaround: TurnaroundState
    air_turnaround: AirTurnaroundState
    sprinting: SprintingState
    stun: StunState
    in_air: InAirState
    dodge: DodgeState
    attack: AttackState
    dash: DashState
    backdash: BackDashState
    ko: KOState
    taunt: TauntState

    @classmethod
    def create(cls, player: Player) -> Self:
        return cls(**{key: state_type(player) for key, state_type in get_type_hints(cls).items()})
