from __future__ import annotations

from typing import TYPE_CHECKING, override

from ai2.game.constants import FPS
from ai2.game.core.enums import Facing, MoveType
from ai2.game.core.keys import Key
from ai2.game.physics.kinematics import move_toward
from ai2.game.player.input import TurnOutcome
from ai2.game.player.states.base import INPUT_DEADZONE, PlayerObjectState

if TYPE_CHECKING:
    from ai2.game.player.player import Player

KO_FRAMES = FPS * 3


class GroundState(PlayerObjectState):
    """Standing on a surface; the base of every grounded state."""

    @staticmethod
    def get_ground_state(player: Player) -> PlayerObjectState:
        if abs(player.input.raw_horizontal) > INPUT_DEADZONE:
            return player.states.walking
        return player.states.standing

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None or not self.controllable:
            return new_state

        player = self._player
        direction = player.input.raw_horizontal
        near_still = abs(direction) < INPUT_DEADZONE
        on_floor = player.is_on_floor()
        jumping = self._just_pressed(Key.SPACE) and on_floor
        if jumping:
            player.set_velocity(player.body.velocity.x, -player.tuning.jump_speed)
            if not near_still:
                player.face(Facing.from_direction(direction))
        if jumping or not on_floor:
            return self._take_off()

        if near_still and self._just_pressed(Key.L) and self._dodge_cooldown <= 0:
            self._dodge_cooldown = player.tuning.grounded_dodge_cooldown
            dodge_state = player.states.dodge
            dodge_state.set_grounded(True)
            return dodge_state

        move_type = player.get_move()
        if move_type != MoveType.NONE:
            attack_state = player.states.attack
            attack_state.refresh()
            attack_state.give_move(move_type)
            return attack_state

        if self._just_pressed(Key.G):
            return player.states.taunt
        return None

    def _take_off(self) -> PlayerObjectState:
        in_air = self._player.states.in_air
        in_air.refresh()
        return in_air

    def _turn_state(self) -> PlayerObjectState:
        """Backdash if dash was pressed on the same frame as the turn, else turn around."""
        if self._just_pressed(Key.L):
            return self._player.states.backdash
        return self._player.states.turnaround

    def _on_moving_platform(self) -> bool:
        player = self._player
        return player.touches_moving_platform() and not self._held(Key.S) and player.is_on_floor()

    def _locomotion_transition(self) -> PlayerObjectState | None:
        """Turn, stop or dash transitions shared by walking and sprinting."""
        player = self._player
        facing = player.facing
        opposite_just_pressed = self._just_pressed(Key.backward(facing))
        original_held = self._held(Key.forward(facing))
        opposite_held = self._held(Key.backward(facing))
        if opposite_just_pressed or (not original_held and opposite_held):
            return self._turn_state()

        if player.input.no_horizontal:
            return player.states.standing

        if self._just_pressed(Key.L):
            return player.states.dash
        return None


class WalkingState(GroundState):
    observation_index = 0
    body_animation = "walk"

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        new_state = self._locomotion_transition()
        if new_state is not None:
            return new_state

        player = self._player
        tuning = player.tuning
        if self._on_moving_platform():
            platform_velocity = player.moving_platform_velocity
            player.set_velocity(
                int(player.facing) * tuning.move_speed + platform_velocity[0],
                player.body.velocity.y + platform_velocity[1],
            )
            return None

        self._set_velocity_x(int(player.facing) * tuning.move_speed)
        return None


class SprintingState(GroundState):
    observation_index = 4
    body_animation = "run"

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        new_state = self._locomotion_transition()
        if new_state is not None:
            return new_state

        self._set_velocity_x(int(self._player.facing) * self._player.tuning.run_speed)
        return None


class StandingState(GroundState):
    observation_index = 1
    body_animation = "idle"

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        player = self._player
        direction = player.input.raw_horizontal
        if player.facing.turn_check(direction):
            return self._turn_state()
        if abs(direction) > INPUT_DEADZONE:
            player.face(Facing.from_direction(direction))
            return player.states.walking
        if self._on_moving_platform():
            player.set_velocity(*player.moving_platform_velocity)
            return None

        self._set_velocity_x(move_toward(player.body.velocity.x, 0, player.tuning.move_speed))
        return None


class TurnaroundState(GroundState):
    observation_index = 2
    body_animation = "turn"

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._turnaround_timer = 0

    @override
    def enter(self) -> None:
        self._turnaround_timer = self._player.tuning.turnaround_time

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        if self._turnaround_timer <= 0:
            return self._finish_turn()

        player = self._player
        if self._just_pressed(Key.SPACE) and player.is_on_floor():
            player.face(player.facing.flip())
            player.set_velocity(player.body.velocity.x, -player.tuning.jump_speed)
            return player.states.in_air

        if self._just_pressed(Key.L):
            return player.states.backdash

        self._turnaround_timer = max(0, self._turnaround_timer - 1)
        return None

    def _finish_turn(self) -> PlayerObjectState:
        player = self._player
        old_facing = player.facing
        outcome = player.input.horizontal_state.turn_outcome(old_facing)
        player.face(old_facing.flip())
        match outcome:
            case TurnOutcome.CONTINUE:
                return player.states.walking
            case TurnOutcome.TURN_AGAIN:
                return player.states.turnaround
            case TurnOutcome.STOP:
                return player.states.standing


class KOState(GroundState):
    observation_index = 11
    controllable = False
    body_animation = "hurt_up"

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._timer = 0

    @override
    def enter(self) -> None:
        player = self._player
        player.report_knockout()
        self._timer = KO_FRAMES
        player.lose_stock()
        player.freeze()

    @override
    def exit(self) -> None:
        self._player.unfreeze()

    @override
    def physics_process(self) -> PlayerObjectState | None:
        # The base checks (stun hand-off, killbox) run for their side effects only; KO never leaves early.
        super().physics_process()

        self._timer -= 1
        if self._timer > 0:
            return None

        self._player.respawn()
        in_air = self._player.states.in_air
        in_air.set_counters(0, 0)
        return in_air


class DashState(GroundState):
    observation_index = 9
    body_animation = "run"

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._dash_timer = 0.0

    @override
    def enter(self) -> None:
        self._dash_timer = self._player.tuning.dash_time

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        self._set_velocity_x(int(self._player.facing) * self._player.tuning.dash_speed)
        self._dash_timer = max(0, self._dash_timer - 1)
        if self._dash_timer <= 0:
            return self._player.states.sprinting
        return None


class BackDashState(GroundState):
    observation_index = 10
    controllable = False
    body_animation = "backdash"

    def __init__(self, player: Player) -> None:
        super().__init__(player)
        self._backdash_timer = 0

    @override
    def enter(self) -> None:
        self._backdash_timer = self._player.tuning.backdash_time

    @override
    def physics_process(self) -> PlayerObjectState | None:
        new_state = super().physics_process()
        if new_state is not None:
            return new_state

        self._set_velocity_x(-int(self._player.facing) * self._player.tuning.backdash_speed)
        self._backdash_timer = max(0, self._backdash_timer - 1)
        if self._backdash_timer <= 0:
            return GroundState.get_ground_state(self._player)
        return None
