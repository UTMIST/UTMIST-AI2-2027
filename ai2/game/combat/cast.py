from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

from ai2.game.combat.frame_changes import CastFrameChanges, JsonDict
from ai2.game.combat.hitbox import CheckPoint, Hitbox

# Asset timings are authored at 60 fps; the engine runs at 30.
ASSET_FRAMES_PER_ENGINE_FRAME = 2


@dataclass(frozen=True, slots=True)
class CastSpec:
    """Parsed, immutable description of one cast of a power."""

    startup_frames: int = 0
    attack_frames: int = 0
    base_damage: float = 0
    variable_force: float = 0.0
    fixed_force: float = 0.0
    hit_angle_deg: float = 0.0
    must_be_held: bool = False
    collision_check_points: tuple[CheckPoint, ...] = ()
    hitboxes: tuple[Hitbox, ...] = ()
    frame_changes: dict[int, CastFrameChanges] = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: JsonDict) -> Self:
        frame_changes: dict[int, CastFrameChanges] = {}
        for change_data in data.get("frameChanges", []):
            frame_changes.setdefault(
                change_data["frame"] // ASSET_FRAMES_PER_ENGINE_FRAME, CastFrameChanges.from_json(change_data)
            )
        return cls(
            startup_frames=data.get("startupFrames", 0) // ASSET_FRAMES_PER_ENGINE_FRAME,
            attack_frames=data.get("attackFrames", 0) // ASSET_FRAMES_PER_ENGINE_FRAME,
            base_damage=data.get("baseDamage", 0),
            variable_force=data.get("variableForce", 0.0),
            fixed_force=data.get("fixedForce", 0.0),
            hit_angle_deg=data.get("hitAngleDeg", 0.0),
            must_be_held=data.get("mustBeHeld", False),
            collision_check_points=tuple(
                CheckPoint.from_json(point) for point in data.get("collisionCheckPoints", [])
            ),
            hitboxes=tuple(Hitbox.from_json(hitbox) for hitbox in data.get("hitboxes", [])),
            frame_changes=frame_changes,
        )


class Cast:
    """A cast being played: its spec plus the current frame."""

    def __init__(self, spec: CastSpec) -> None:
        self._spec = spec
        self._frame_idx = 0

    @property
    def spec(self) -> CastSpec:
        return self._spec

    @property
    def frame_idx(self) -> int:
        return self._frame_idx

    @property
    def in_startup(self) -> bool:
        return self._frame_idx < self._spec.startup_frames

    def advance(self) -> None:
        self._frame_idx += 1

    def get_frame_changes(self, frame_idx: int) -> CastFrameChanges | None:
        return self._spec.frame_changes.get(frame_idx)
