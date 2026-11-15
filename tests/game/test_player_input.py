from ai2.game import Facing
from ai2.game.player import HorizontalState
from ai2.game.player.input import KeyStatus, TurnOutcome

PRESSED = KeyStatus(just_pressed=True, held=True)
RELEASED = KeyStatus(just_released=True)
IDLE = KeyStatus()


def test_pressing_the_second_direction_while_holding_the_first_remembers_the_order() -> None:
    state = HorizontalState.NONE.register_keys(IDLE, PRESSED)
    assert state is HorizontalState.RIGHT

    state = state.register_keys(PRESSED, KeyStatus(held=True))
    assert state is HorizontalState.RIGHT_LEFT

    state = state.register_keys(IDLE, RELEASED)
    assert state is HorizontalState.LEFT

    assert state.register_keys(RELEASED, IDLE) is HorizontalState.NONE


def test_releasing_and_pressing_in_the_same_frame_applies_the_release_first() -> None:
    assert HorizontalState.LEFT.register_keys(RELEASED, PRESSED) is HorizontalState.RIGHT


def test_a_turn_continues_toward_the_last_pressed_direction_and_stops_without_one() -> None:
    assert HorizontalState.LEFT.turn_outcome(Facing.RIGHT) is TurnOutcome.CONTINUE
    assert HorizontalState.RIGHT.turn_outcome(Facing.RIGHT) is TurnOutcome.TURN_AGAIN
    assert HorizontalState.NONE.turn_outcome(Facing.RIGHT) is TurnOutcome.STOP
