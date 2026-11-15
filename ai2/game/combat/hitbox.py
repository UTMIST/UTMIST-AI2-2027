from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from ai2.game.combat.frame_changes import JsonDict


@dataclass(frozen=True, slots=True)
class CheckPoint:
    """A point of a cast, as an offset from the caster in move-data units."""

    x_offset: float
    y_offset: float

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(x_offset=data["xOffset"], y_offset=data["yOffset"])


@dataclass(frozen=True, slots=True)
class Hitbox:
    """A capsule that hurts the opponent, placed relative to the caster in move-data units."""

    x_offset: float
    y_offset: float
    width: float
    height: float

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            x_offset=data["xOffset"], y_offset=data["yOffset"], width=data["width"], height=data["height"]
        )
