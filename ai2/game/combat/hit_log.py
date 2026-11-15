from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ai2.game.combat.combatant import Combatant


class HitLog:
    """The agents a move has hit so far; the first one is what a position target pulls."""

    def __init__(self) -> None:
        self._agents: list[Combatant] = []
        self._first: Combatant | None = None

    @property
    def agents(self) -> tuple[Combatant, ...]:
        return tuple(self._agents)

    @property
    def first(self) -> Combatant | None:
        return self._first

    def register(self, agent: Combatant) -> None:
        if self._first is None:
            self._first = agent
        if agent not in self._agents:
            self._agents.append(agent)
