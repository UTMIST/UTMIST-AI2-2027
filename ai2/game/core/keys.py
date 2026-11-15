from enum import StrEnum

from ai2.game.core.enums import Facing

PRESS_THRESHOLD = 0.5


class Key(StrEnum):
    """Keys in action-vector order; the member order is the action layout."""

    W = "W"
    A = "A"
    S = "S"
    D = "D"
    SPACE = "space"
    H = "h"
    L = "l"
    J = "j"
    K = "k"
    G = "g"

    @property
    def action_index(self) -> int:
        """Position of this key in the action vector."""
        return tuple(Key).index(self)

    @staticmethod
    def forward(facing: Facing) -> "Key":
        """The horizontal key that moves in the direction `facing` points."""
        return Key.D if facing == Facing.RIGHT else Key.A

    @staticmethod
    def backward(facing: Facing) -> "Key":
        """The horizontal key that moves against the direction `facing` points."""
        return Key.A if facing == Facing.RIGHT else Key.D
