from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from ai2.game.constants import KILL_BOX_HALF_HEIGHT, KILL_BOX_HALF_WIDTH

if TYPE_CHECKING:
    from ai2.game.core.keys import Key
    from ai2.game.player.player import Player

Color = tuple[int, int, int]

INPUT_DEADZONE = 1e-2
MAX_JUMPS = 2
MAX_RECOVERIES = 1
DEFAULT_HURTBOX_COLOR: Color = (247, 215, 5)


class PlayerObjectState:
    """One node of the player's state machine; `physics_process` returns the next state or None."""

    # Index of the state in the observation vector; part of the observation contract.
    observation_index: ClassVar[int]
    controllable: ClassVar[bool] = True
    # None means the state chooses its body animation itself.
    body_animation: ClassVar[str | None] = None
    hurtbox_color: ClassVar[Color] = DEFAULT_HURTBOX_COLOR

    def __init__(self, player: Player) -> None:
        self._player = player
        self._dodge_cooldown = 0
        self._stun_time_stored = 0
        self._jumps_left = 0
        self._recoveries_left = 0

    @property
    def jumps_left(self) -> int:
        return self._jumps_left

    @property
    def recoveries_left(self) -> int:
        return self._recoveries_left

    @property
    def dodge_timer(self) -> int:
        """Frames left in the current dodge; 0 in every other state."""
        return 0

    @property
    def stun_frames(self) -> int:
        """Frames left in the current stun; 0 in every other state."""
        return 0

    @property
    def move_type_code(self) -> int:
        """The move being played as an observation value; 0 for states that play no move."""
        return 0

    def enter(self) -> None:
        pass

    def exit(self) -> None:
        pass

    def queue_stun(self, frames: int) -> None:
        """Stun the player for `frames` once this state next steps."""
        self._stun_time_stored = frames

    def vulnerable(self) -> bool:
        return True

    def refresh(self) -> None:
        self._jumps_left = MAX_JUMPS
        self._recoveries_left = MAX_RECOVERIES

    def set_counters(self, jumps_left: int, recoveries_left: int) -> None:
        """Take over the jump and recovery counts of the state the player came from."""
        self._jumps_left = jumps_left
        self._recoveries_left = recoveries_left

    def set_jumps_left(self, jumps_left: int) -> None:
        self._jumps_left = jumps_left

    def carried_jumps_left(self) -> int | None:
        """Jumps to hand to the stun state when hit, or None if this state has no jump bookkeeping."""
        return None

    def reset(self, old: PlayerObjectState) -> None:
        self._stun_time_stored = 0
        self._dodge_cooldown = old._dodge_cooldown

    def animations(self) -> tuple[str | None, str | None]:
        """Names of the (body, attack) animations to play this frame."""
        return self.body_animation, None

    def physics_process(self) -> PlayerObjectState | None:
        player = self._player
        position = player.body.position
        if abs(position.x) > KILL_BOX_HALF_WIDTH or abs(position.y) > KILL_BOX_HALF_HEIGHT:
            return player.states.ko

        if self._stun_time_stored > 0:
            stun_state = player.states.stun
            if self is stun_state:
                player.report_hit_during_stun()
            stun_state.set_stun(self._stun_time_stored)
            self._stun_time_stored = 0
            jumps_left = self.carried_jumps_left()
            if jumps_left is not None:
                stun_state.set_jumps_left(jumps_left)
            return stun_state

        self._dodge_cooldown = max(0, self._dodge_cooldown - 1)
        return None

    def _just_pressed(self, key: Key) -> bool:
        return self._player.just_pressed(key)

    def _held(self, key: Key) -> bool:
        return self._player.is_holding(key)

    def _set_velocity_x(self, vel_x: float) -> None:
        self._player.set_velocity(vel_x, self._player.body.velocity.y)
