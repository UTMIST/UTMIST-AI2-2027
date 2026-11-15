from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from ai2.game.core.enums import Facing
from ai2.game.core.keys import PRESS_THRESHOLD, Key

if TYPE_CHECKING:
    import numpy as np


@dataclass(slots=True)
class KeyStatus:
    just_pressed: bool = False
    held: bool = False
    just_released: bool = False


class TurnOutcome(Enum):
    """What follows a finished turnaround, given the horizontal keys still held."""

    CONTINUE = 0
    TURN_AGAIN = 1
    STOP = 2


class HorizontalState(Enum):
    """Which of left/right are held, remembering which was pressed last."""

    NONE = 0
    LEFT = 1
    RIGHT = 2
    LEFT_RIGHT = 3
    RIGHT_LEFT = 4

    def remove(self, facing: Facing) -> HorizontalState:
        return _AFTER_RELEASE.get((self, facing), self)

    def stack(self, facing: Facing) -> HorizontalState:
        return _AFTER_PRESS.get((self, facing), self)

    def register_keys(self, left_status: KeyStatus, right_status: KeyStatus) -> HorizontalState:
        output = self
        if left_status.just_released:
            output = output.remove(Facing.LEFT)
        if right_status.just_released:
            output = output.remove(Facing.RIGHT)

        if right_status.just_pressed:
            output = output.stack(Facing.RIGHT)
        if left_status.just_pressed:
            output = output.stack(Facing.LEFT)

        return output

    def turn_outcome(self, old_facing: Facing) -> TurnOutcome:
        """Where to go after turning away from `old_facing`: the last key pressed decides."""
        last_direction = _LAST_DIRECTION[self]
        if -int(old_facing) == last_direction:
            return TurnOutcome.CONTINUE
        if int(old_facing) == last_direction:
            return TurnOutcome.TURN_AGAIN
        return TurnOutcome.STOP


# Transitions keyed by (current state, side of the key that changed).
_AFTER_RELEASE: dict[tuple[HorizontalState, Facing], HorizontalState] = {
    (HorizontalState.LEFT, Facing.LEFT): HorizontalState.NONE,
    (HorizontalState.LEFT_RIGHT, Facing.LEFT): HorizontalState.RIGHT,
    (HorizontalState.RIGHT_LEFT, Facing.LEFT): HorizontalState.RIGHT,
    (HorizontalState.RIGHT, Facing.RIGHT): HorizontalState.NONE,
    (HorizontalState.LEFT_RIGHT, Facing.RIGHT): HorizontalState.LEFT,
    (HorizontalState.RIGHT_LEFT, Facing.RIGHT): HorizontalState.LEFT,
}
_AFTER_PRESS: dict[tuple[HorizontalState, Facing], HorizontalState] = {
    (HorizontalState.NONE, Facing.LEFT): HorizontalState.LEFT,
    (HorizontalState.NONE, Facing.RIGHT): HorizontalState.RIGHT,
    (HorizontalState.LEFT, Facing.RIGHT): HorizontalState.LEFT_RIGHT,
    (HorizontalState.RIGHT, Facing.LEFT): HorizontalState.RIGHT_LEFT,
}
_LAST_DIRECTION: dict[HorizontalState, int] = {
    HorizontalState.NONE: 0,
    HorizontalState.LEFT: -1,
    HorizontalState.RIGHT: 1,
    HorizontalState.LEFT_RIGHT: 1,
    HorizontalState.RIGHT_LEFT: -1,
}


def _axis(positive: KeyStatus, negative: KeyStatus) -> float:
    return (1.0 if positive.held else 0.0) + (-1.0 if negative.held else 0.0)


class PlayerInputHandler:
    """Turns the action vector into per-key edge/held status and movement axes."""

    def __init__(self) -> None:
        self._status: dict[Key, KeyStatus] = {key: KeyStatus() for key in Key}
        self._raw_vertical = 0.0
        self._raw_horizontal = 0.0
        self._no_horizontal = True
        self._horizontal_state = HorizontalState.NONE

    @property
    def raw_vertical(self) -> float:
        return self._raw_vertical

    @property
    def raw_horizontal(self) -> float:
        return self._raw_horizontal

    @property
    def no_horizontal(self) -> bool:
        return self._no_horizontal

    @property
    def horizontal_state(self) -> HorizontalState:
        return self._horizontal_state

    def just_pressed(self, key: Key) -> bool:
        return self._status[key].just_pressed

    def held(self, key: Key) -> bool:
        return self._status[key].held

    def update(self, action: np.ndarray) -> None:
        """Read key states from `action` (a value above `PRESS_THRESHOLD` means pressed)."""
        for key, value in zip(Key, action, strict=False):
            status = self._status[key]
            current = bool(value > PRESS_THRESHOLD)
            previous = status.held
            status.just_pressed = not previous and current
            status.just_released = previous and not current
            status.held = current

        up, down = self._status[Key.W], self._status[Key.S]
        left, right = self._status[Key.A], self._status[Key.D]
        self._raw_vertical = _axis(up, down)
        self._raw_horizontal = _axis(right, left)
        self._no_horizontal = not right.held and not left.held
        self._horizontal_state = self._horizontal_state.register_keys(left, right)

    def __repr__(self) -> str:
        statuses = ", ".join(
            f"{key}: (just_pressed={status.just_pressed}, held={status.held}, "
            f"just_released={status.just_released})"
            for key, status in self._status.items()
        )
        return (
            f"PlayerInputHandler({statuses}, "
            f"raw_horizontal={self._raw_horizontal}, raw_vertical={self._raw_vertical})"
        )
