from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Self

type JsonDict = dict[str, Any]


@dataclass(frozen=True, slots=True)
class DealtPositionTarget:
    """Pulls hit agents toward an offset from the caster; `mult` scales the pulling velocity."""

    x_offset: float = 0
    y_offset: float = 0
    mult: float = 2.0
    active: bool = False

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            x_offset=data.get("xOffset", 0),
            y_offset=data.get("yOffset", 0),
            mult=data.get("mult", 2.0),
            active=data.get("active", False),
        )


@dataclass(frozen=True, slots=True)
class CasterVelocitySet:
    """Sets the caster's velocity from a magnitude and an angle."""

    magnitude: float = 0.0
    direction_deg: float = 0.0
    active: bool = False

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            magnitude=data.get("magnitude", 0.0),
            direction_deg=data.get("directionDeg", 0.0),
            active=data.get("active", False),
        )


@dataclass(frozen=True, slots=True)
class VelocityXY:
    """Per-axis velocity change; the asset's y axis points up, so `magnitude_y` is stored negated."""

    magnitude_x: float = 0.0
    magnitude_y: float = 0.0
    active_x: bool = False
    active_y: bool = False

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            magnitude_x=data.get("magnitudeX", 0.0),
            magnitude_y=-data.get("magnitudeY", 0.0),
            active_x=data.get("activeX", False),
            active_y=data.get("activeY", False),
        )


@dataclass(frozen=True, slots=True)
class HitPosSetXY:
    """Moves hit agents to an offset from the caster, per axis."""

    position_x: float = 0.0
    position_y: float = 0.0
    active_x: bool = False
    active_y: bool = False

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            position_x=data.get("positionX", 0.0),
            position_y=data.get("positionY", 0.0),
            active_x=data.get("activeX", False),
            active_y=data.get("activeY", False),
        )


@dataclass(frozen=True, slots=True)
class CasterVelocityDampXY:
    """Multiplies the caster's velocity by a factor, per axis."""

    damp_x: float = 1.0
    damp_y: float = 1.0
    active_x: bool = False
    active_y: bool = False

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            damp_x=data.get("dampX", 1.0),
            damp_y=data.get("dampY", 1.0),
            active_x=data.get("activeX", False),
            active_y=data.get("activeY", False),
        )


def _optional[T](data: JsonDict, key: str, parse: Callable[[JsonDict], T]) -> T | None:
    return parse(data[key]) if key in data else None


@dataclass(frozen=True, slots=True)
class CastFrameChanges:
    """Everything a cast modifies on one of its frames; absent changes are None."""

    dealt_position_target: DealtPositionTarget | None = None
    caster_velocity_set: CasterVelocitySet | None = None
    caster_velocity_set_xy: VelocityXY | None = None
    caster_velocity_add_xy: VelocityXY | None = None
    hit_velocity_add_xy: VelocityXY | None = None
    hit_velocity_set_xy: VelocityXY | None = None
    hit_pos_set_xy: HitPosSetXY | None = None
    caster_velocity_damp_xy: CasterVelocityDampXY | None = None

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        return cls(
            dealt_position_target=_optional(data, "dealtPositionTarget", DealtPositionTarget.from_json),
            caster_velocity_set=_optional(data, "casterVelocitySet", CasterVelocitySet.from_json),
            caster_velocity_set_xy=_optional(data, "casterVelocitySetXY", VelocityXY.from_json),
            caster_velocity_add_xy=_optional(data, "casterVelocityAddXY", VelocityXY.from_json),
            hit_velocity_add_xy=_optional(data, "hitVelocityAddXY", VelocityXY.from_json),
            hit_velocity_set_xy=_optional(data, "hitVelocitySetXY", VelocityXY.from_json),
            hit_pos_set_xy=_optional(data, "hitPosSetXY", HitPosSetXY.from_json),
            caster_velocity_damp_xy=_optional(data, "casterVelocityDampXY", CasterVelocityDampXY.from_json),
        )
