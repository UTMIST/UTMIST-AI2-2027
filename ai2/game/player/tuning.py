from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PlayerTuning:
    """Movement constants; speeds are in world units per second, times in frames."""

    fast_fall_ease: float
    in_air_ease: float
    jump_cooldown: float
    dash_time: float
    move_speed: float = 6.75
    jump_speed: float = 8.9
    max_fall_speed: float = 12
    bounce_coef: float = 0.7
    run_speed: float = 8
    dash_speed: float = 10
    backdash_speed: float = 4
    turnaround_time: int = 1
    taunt_time: int = 30
    backdash_time: int = 7
    dodge_time: int = 10
    grounded_dodge_cooldown: int = 30
    air_dodge_cooldown: int = 82

    @classmethod
    def for_fps(cls, fps: float) -> PlayerTuning:
        return cls(
            fast_fall_ease=14.25 / fps,
            in_air_ease=10.75 / fps,
            jump_cooldown=fps * 0.2,
            dash_time=fps * 0.3,
        )
