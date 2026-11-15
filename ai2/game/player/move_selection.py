from dataclasses import dataclass
from enum import Enum

from ai2.game.core.enums import MoveType


class MoveDirection(Enum):
    NEUTRAL = 0
    DOWN = 1
    SIDE = 2


@dataclass(frozen=True, slots=True)
class CompactMoveState:
    """The inputs that choose a move: grounded or aerial, light or heavy, and the direction held."""

    grounded: bool
    heavy: bool
    direction: MoveDirection


MOVE_BY_STATE: dict[CompactMoveState, MoveType] = {
    CompactMoveState(True, False, MoveDirection.NEUTRAL): MoveType.NLIGHT,
    CompactMoveState(True, False, MoveDirection.DOWN): MoveType.DLIGHT,
    CompactMoveState(True, False, MoveDirection.SIDE): MoveType.SLIGHT,
    CompactMoveState(True, True, MoveDirection.NEUTRAL): MoveType.NSIG,
    CompactMoveState(True, True, MoveDirection.DOWN): MoveType.DSIG,
    CompactMoveState(True, True, MoveDirection.SIDE): MoveType.SSIG,
    CompactMoveState(False, False, MoveDirection.NEUTRAL): MoveType.NAIR,
    CompactMoveState(False, False, MoveDirection.DOWN): MoveType.DAIR,
    CompactMoveState(False, False, MoveDirection.SIDE): MoveType.SAIR,
    CompactMoveState(False, True, MoveDirection.NEUTRAL): MoveType.RECOVERY,
    CompactMoveState(False, True, MoveDirection.DOWN): MoveType.GROUNDPOUND,
    CompactMoveState(False, True, MoveDirection.SIDE): MoveType.RECOVERY,
}
