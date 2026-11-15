from __future__ import annotations

import random
from typing import TYPE_CHECKING, ClassVar, override

from ai2.game.core.enums import Facing, MoveType
from ai2.game.core.keys import Key
from ai2.game.physics.kinematics import move_toward
from ai2.game.player.input import TurnOutcome
from ai2.game.player.states.base import PlayerObjectState
from ai2.game.player.states.ground import GroundState

if TYPE_CHECKING:
    from ai2.game.player.player import Player

TAUNT_ANIMATIONS = ("altroll", "alhappy", "alkai")


class InAirState(PlayerObjectState):
    """Airborne and controllable: steer, jump, dodge or attack."""

    observation_index = 6
    # Only the plain in-air state may start an air turnaround.
    can_air_turn: ClassVar[bool] = True

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._jump_timer: float = 0

    @override
    def refresh(self) -> None:
        super().refresh()
        self._jump_timer = 0

    def set_jumps(self, jump_timer: float, jumps_left: int, recoveries_left: int) -> None:
        self._jump_timer = jump_timer
        self.set_counters(jumps_left, recoveries_left)

    @override
    def carried_jumps_left(self) -> int | None:
        return self._jumps_left

    def can_jump(self) -> bool:
        return self._jump_timer <= 0 and self._jumps_left > 0

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None or not self.controllable:
            return new_state

        player = self._player
        direction = player.input.raw_horizontal
        if self.can_air_turn and player.facing.turn_check(direction):
            air_turn = player.states.air_turnaround
            air_turn.set_jumps(self._jump_timer, self._jumps_left, self._recoveries_left)
            return air_turn

        self._steer(direction)

        if player.is_on_floor():
            return GroundState.get_ground_state(player)

        self._try_jump(direction)

        if self._just_pressed(Key.L) and self._dodge_cooldown <= 0:
            self._dodge_cooldown = player.tuning.air_dodge_cooldown
            dodge_state = player.states.dodge
            dodge_state.set_jumps(self._jump_timer, self._jumps_left, self._recoveries_left)
            dodge_state.set_grounded(False)
            return dodge_state

        return self._attack_transition()

    def _steer(self, direction: float) -> None:
        player = self._player
        tuning = player.tuning
        velocity = player.body.velocity
        if player.input.raw_vertical < -0.5 and velocity.y > 0:
            vel_y = move_toward(velocity.y, tuning.max_fall_speed, tuning.fast_fall_ease)
        else:
            vel_y = min(velocity.y, tuning.max_fall_speed)

        vel_x = move_toward(velocity.x, direction * tuning.move_speed, tuning.in_air_ease)
        player.set_velocity(vel_x, vel_y)

    def _try_jump(self, direction: float) -> None:
        player = self._player
        if self._just_pressed(Key.SPACE) and self.can_jump():
            player.set_velocity(player.body.velocity.x, -player.tuning.jump_speed)
            player.face(Facing.from_direction(direction))
            self._jump_timer = player.tuning.jump_cooldown
            self._jumps_left -= 1

        self._jump_timer = max(0, self._jump_timer - 1)

    def _attack_transition(self) -> PlayerObjectState | None:
        move_type = self._player.get_move()
        if move_type == MoveType.NONE:
            return None
        if move_type == MoveType.RECOVERY:
            if self._recoveries_left <= 0:
                return None
            self._recoveries_left -= 1
        return self._start_attack(move_type)

    @override
    def animations(self) -> tuple[str | None, str | None]:
        if self.body_animation is not None:
            return super().animations()
        return ("alup" if self._player.body.velocity.y < 0 else "aldown"), None

    def _start_attack(self, move_type: MoveType) -> PlayerObjectState:
        attack_state = self._player.states.attack
        attack_state.set_counters(self._jumps_left, self._recoveries_left)
        attack_state.give_move(move_type)
        return attack_state


class TauntState(InAirState):
    """The taunt animation; the player cannot act until it ends."""

    observation_index = 12
    controllable = False

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._taunt_timer = 0
        self._seed = 0

    @override
    def carried_jumps_left(self) -> int | None:
        return None

    @override
    def enter(self) -> None:
        self._taunt_timer = self._player.tuning.taunt_time
        self._seed = random.randint(0, 2)

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        self._taunt_timer = max(0, self._taunt_timer - 1)
        if self._taunt_timer <= 0:
            # Taunts are only started from the ground, so they always end on the ground.
            return GroundState.get_ground_state(self._player)
        return None

    @override
    def animations(self) -> tuple[str | None, str | None]:
        return TAUNT_ANIMATIONS[self._seed % len(TAUNT_ANIMATIONS)], None


class AirTurnaroundState(InAirState):
    """Turning around in mid-air; air control resumes after `turnaround_time` frames."""

    observation_index = 3
    can_air_turn = False
    body_animation = "turn"

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._turnaround_timer = 0

    @override
    def enter(self) -> None:
        self._turnaround_timer = self._player.tuning.turnaround_time
        self._set_velocity_x(self._player.body.velocity.x / 3)

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        if self._turnaround_timer <= 0:
            player = self._player
            old_facing = player.facing
            outcome = player.input.horizontal_state.turn_outcome(old_facing)
            player.face(old_facing.flip())
            next_state = (
                player.states.air_turnaround if outcome is TurnOutcome.TURN_AGAIN else player.states.in_air
            )
            next_state.set_jumps(self._jump_timer, self._jumps_left, self._recoveries_left)
            return next_state

        self._turnaround_timer = max(0, self._turnaround_timer - 1)
        return None


class StunState(InAirState):
    """Hit and unable to act for the stun duration."""

    observation_index = 5
    controllable = False
    body_animation = "hurt_up"
    hurtbox_color = (67, 217, 240)

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._stun_frames = 0

    @property
    @override
    def stun_frames(self) -> int:
        return self._stun_frames

    def set_stun(self, stun_frames: int) -> None:
        self._stun_frames = stun_frames

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        player = self._player
        self._stun_frames = max(0, self._stun_frames - 1)

        vel_x = move_toward(player.body.velocity.x, 0, player.tuning.in_air_ease / 1.5)
        self._set_velocity_x(vel_x)

        if self._stun_frames > 0:
            if player.is_on_floor() and player.body.velocity.y > 0:
                player.set_velocity(vel_x, -player.body.velocity.y * player.tuning.bounce_coef)
            return None

        if player.is_on_floor():
            return GroundState.get_ground_state(player)
        in_air = player.states.in_air
        in_air.set_jumps_left(max(1, self._jumps_left))
        return in_air


class DodgeState(InAirState):
    """Invulnerable and weightless for `dodge_time` frames."""

    observation_index = 7
    controllable = False
    body_animation = "dodge"
    hurtbox_color = (180, 180, 180)

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._dodge_timer = 0
        self._grounded = False
        # Dodges started on the ground never receive jump counters, so they must not hand them on.
        self._has_jump_counters = False

    @property
    @override
    def dodge_timer(self) -> int:
        return self._dodge_timer

    def set_grounded(self, grounded: bool) -> None:
        self._grounded = grounded

    @override
    def set_jumps(self, jump_timer: float, jumps_left: int, recoveries_left: int) -> None:
        super().set_jumps(jump_timer, jumps_left, recoveries_left)
        self._has_jump_counters = True

    @override
    def carried_jumps_left(self) -> int | None:
        return self._jumps_left if self._has_jump_counters else None

    @override
    def vulnerable(self) -> bool:
        return False

    @override
    def enter(self) -> None:
        self._dodge_timer = self._player.tuning.dodge_time
        self._player.freeze()

    @override
    def exit(self) -> None:
        self._player.unfreeze()

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        self._dodge_timer = max(0, self._dodge_timer - 1)
        if self._dodge_timer > 0:
            return None
        if self._grounded:
            return GroundState.get_ground_state(self._player)
        in_air = self._player.states.in_air
        in_air.set_jumps(0, self._jumps_left, self._recoveries_left)
        return in_air
