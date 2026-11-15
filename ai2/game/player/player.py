from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, override

import numpy as np
import pygame
import pymunk

from ai2.game.constants import ALL_CATS, BRAWL_TO_UNITS, PLAYER, PLAYER_CAT, WEAPON_CAT
from ai2.game.core.enums import AgentLabel, Facing, MoveType, WeaponType
from ai2.game.core.keys import Key
from ai2.game.physics.capsule import CapsuleCollider, move_data_to_world
from ai2.game.player.animation_tables import ATTACK_ANIMATIONS, AttackAnimations
from ai2.game.player.input import PlayerInputHandler
from ai2.game.player.move_selection import MOVE_BY_STATE, CompactMoveState, MoveDirection
from ai2.game.player.renderer import PlayerRenderer
from ai2.game.player.states import AttackState, PlayerObjectState, PlayerStates
from ai2.game.world.game_object import GameObject

if TYPE_CHECKING:
    from ai2.game.combat.hitbox import Hitbox
    from ai2.game.combat.move_manager import Move
    from ai2.game.player.tuning import PlayerTuning
    from ai2.game.player.world import PlayerWorld
    from ai2.game.rendering.camera import Camera

STARTING_STOCKS = 3
MAX_DAMAGE = 700
BODY_SIZE = (0.87, 1.0)
BODY_MASS = 1
# Effectively infinite: the body never rotates.
BODY_MOMENT = 1e9
BODY_FRICTION = 0.7
HURTBOX_SIZE = (290 // 2, 320 // 2)
KNOCKBACK_TO_VELOCITY = BRAWL_TO_UNITS * 30
PLATFORM_HALF_WIDTH = 1.25
PLATFORM_SURFACE_MARGIN = 0.01
# Where a held or just-dropped weapon sits relative to the player (x is mirrored with the facing).
HELD_WEAPON_OFFSET = (0.1, 0.27)


def _no_gravity_velocity_func(
    body: pymunk.Body, _gravity: tuple[float, float], damping: float, dt: float
) -> None:
    pymunk.Body.update_velocity(body, pymunk.Vec2d(0, 0), damping, dt)


class Player(GameObject):
    """A fighter: its physics body, state machine, input, damage and weapon."""

    def __init__(self, world: PlayerWorld, agent_id: int, start_position: Sequence[float] = (0, 0)) -> None:
        self._world = world
        self._agent_id = agent_id
        self._start_position = start_position
        self._input = PlayerInputHandler()
        self._weapon = WeaponType.PUNCH
        hurtbox_width, hurtbox_height = move_data_to_world(*HURTBOX_SIZE)
        self._hurtbox = CapsuleCollider(center=(0, 0), width=hurtbox_width, height=hurtbox_height)

        self._facing = Facing.RIGHT if start_position[0] < 0 else Facing.LEFT
        self._damage: float = 0
        self._damage_taken_total: float = 0
        self._damage_taken_this_frame: float = 0
        self._damage_done: float = 0
        self._stocks = STARTING_STOCKS
        self._prev_x = start_position[0]
        self._damage_velocity: tuple[float, float] = (0, 0)
        self._target_vel: tuple[float, float] = (0, 0)
        self._cur_action = np.zeros(len(Key))
        self._hitboxes_to_draw: Sequence[Hitbox] = ()

        self._shape, self._body = self._create_body()
        world.space.add(self._shape, self._body)

        self._states = PlayerStates.create(self)
        self._state: PlayerObjectState = self._states.in_air
        self._last_transition = "InAirState"

        self._opponent: Player | None = None
        self._renderer = PlayerRenderer(self)

    @property
    def agent_id(self) -> int:
        return self._agent_id

    @property
    def states(self) -> PlayerStates:
        return self._states

    @property
    def body(self) -> pymunk.Body:
        return self._body

    @property
    def state(self) -> PlayerObjectState:
        return self._state

    @property
    def tuning(self) -> PlayerTuning:
        return self._world.tuning

    @property
    def input(self) -> PlayerInputHandler:
        return self._input

    @property
    def weapon(self) -> WeaponType:
        return self._weapon

    @property
    def facing(self) -> Facing:
        return self._facing

    @property
    def damage(self) -> float:
        return self._damage

    @property
    def damage_taken_total(self) -> float:
        return self._damage_taken_total

    @property
    def damage_taken_this_frame(self) -> float:
        return self._damage_taken_this_frame

    @property
    def damage_done(self) -> float:
        return self._damage_done

    @property
    def stocks(self) -> int:
        return self._stocks

    @property
    def prev_x(self) -> float:
        """The player's x position at the end of the previous frame."""
        return self._prev_x

    @property
    def cur_action(self) -> np.ndarray:
        return self._cur_action

    @property
    def hurtbox_collider(self) -> CapsuleCollider:
        return self._hurtbox

    @property
    def hitboxes_to_draw(self) -> Sequence[Hitbox]:
        return self._hitboxes_to_draw

    @property
    def attack_anims(self) -> AttackAnimations:
        return ATTACK_ANIMATIONS[self._weapon]

    @property
    def move_speed(self) -> float:
        return self.tuning.move_speed

    @property
    def in_air_ease(self) -> float:
        return self.tuning.in_air_ease

    @property
    def agent_label(self) -> AgentLabel:
        """Name of this player's side in environment signals."""
        return AgentLabel.PLAYER if self._agent_id == 0 else AgentLabel.OPPONENT

    @property
    def opponent(self) -> Player:
        if self._opponent is None:
            raise RuntimeError("The player has not been paired with an opponent")
        return self._opponent

    @property
    def moving_platform_velocity(self) -> pymunk.Vec2d:
        return self._world.moving_platform.body.velocity

    def pair_with(self, other: Player) -> None:
        """Make `other` this player's opponent, and this player its opponent."""
        self._opponent = other
        other._opponent = self

    def _create_body(self) -> tuple[pymunk.Poly, pymunk.Body]:
        shape = pymunk.Poly.create_box(None, size=BODY_SIZE)
        shape.collision_type = PLAYER if self._agent_id == 0 else PLAYER + 1
        body = pymunk.Body(BODY_MASS, BODY_MOMENT)
        shape.body = body
        body.position = (self._start_position[0], self._start_position[1])
        shape.friction = BODY_FRICTION
        shape.filter = pymunk.ShapeFilter(categories=PLAYER_CAT, mask=ALL_CATS & ~WEAPON_CAT)
        return shape, body

    def respawn(self) -> None:
        self._body.position = self._start_position
        self._body.velocity = pymunk.Vec2d(0, 0)
        self._damage = 0
        self._target_vel = (0, 0)
        self._weapon = WeaponType.PUNCH

    def equip(self, weapon: WeaponType) -> None:
        self._weapon = weapon

    def drop_weapon(self) -> WeaponType:
        """Let go of the held weapon and return what it was."""
        dropped = self._weapon
        self._weapon = WeaponType.PUNCH
        return dropped

    def held_weapon_position(self) -> tuple[float, float]:
        """World position of the weapon held (or just dropped) by this player."""
        offset_x = -HELD_WEAPON_OFFSET[0] if self._facing == Facing.LEFT else HELD_WEAPON_OFFSET[0]
        position = self._body.position
        return float(position.x) + offset_x, float(position.y) + HELD_WEAPON_OFFSET[1]

    def lose_stock(self) -> None:
        self._stocks -= 1

    def record_damage_dealt(self, amount: float) -> None:
        self._damage_done += amount

    def face(self, facing: Facing) -> None:
        self._facing = facing

    def set_velocity(self, x: float, y: float) -> None:
        self._body.velocity = pymunk.Vec2d(x, y)

    def freeze(self) -> None:
        """Stop and ignore gravity, as during a dodge or a knockout."""
        self._body.velocity_func = _no_gravity_velocity_func
        self._body.velocity = pymunk.Vec2d(0, 0)

    def unfreeze(self) -> None:
        self._body.velocity_func = pymunk.Body.update_velocity
        self._body.velocity = pymunk.Vec2d(0, 0)

    def report_knockout(self) -> None:
        self._world.knockout.emit(agent=self.agent_label)

    def report_hit_during_stun(self) -> None:
        self._world.hit_during_stun.emit(agent=self.agent_label)

    def move_for(self, move_type: MoveType) -> Move:
        """The move the held weapon performs for `move_type`."""
        return self._world.move_tables[self._weapon][move_type]

    def is_vulnerable(self) -> bool:
        return self._state.vulnerable()

    def is_holding(self, key: Key) -> bool:
        return self._input.held(key)

    def just_pressed(self, key: Key) -> bool:
        return self._input.just_pressed(key)

    def apply_damage(self, amount: float, stun_frames: int, knockback: tuple[float, float]) -> None:
        self._damage = min(MAX_DAMAGE, self._damage + amount)
        self._damage_taken_total += amount
        self._damage_taken_this_frame += amount
        self._state.queue_stun(stun_frames)

        if self.is_on_floor() and knockback[1] > 0:
            knockback_y = -knockback[1] * self.tuning.bounce_coef
        else:
            knockback_y = knockback[1]
        self._damage_velocity = (
            knockback[0] * KNOCKBACK_TO_VELOCITY,
            knockback_y * KNOCKBACK_TO_VELOCITY,
        )

        self.opponent.record_damage_dealt(amount)

    def set_position_target_vel(self, vel: tuple[float, float]) -> None:
        self._target_vel = vel

    @override
    def render(self, canvas: pygame.Surface, camera: Camera) -> None:
        self._renderer.render(canvas, camera)

    def is_on_floor(self) -> bool:
        bb = self._shape.cache_bb()
        position = self._body.position
        for ground in self._world.grounds:
            if bb.intersects(ground.shape.cache_bb()) and position[1] <= ground.body.position[1]:
                return True

        # The platform only counts when the player is at or above its surface and within its width.
        platform = self._world.moving_platform
        platform_x, platform_y = platform.body.position
        return (
            bb.intersects(platform.shape.cache_bb())
            and position[1] <= platform_y - PLATFORM_SURFACE_MARGIN
            and (platform_x - PLATFORM_HALF_WIDTH) <= position.x <= (platform_x + PLATFORM_HALF_WIDTH)
        )

    def touches_moving_platform(self) -> bool:
        return self._shape.cache_bb().intersects(self._world.moving_platform.shape.cache_bb())

    def clear_hitboxes_to_draw(self) -> None:
        self._hitboxes_to_draw = ()

    def show_hitboxes(self, hitboxes: Sequence[Hitbox]) -> None:
        self._hitboxes_to_draw = hitboxes

    def get_move(self) -> MoveType:
        heavy = self._input.held(Key.K)
        light = not heavy and self._input.held(Key.J)
        if not (light or heavy):
            return MoveType.NONE

        down = self._input.held(Key.S)
        side = self._input.held(Key.A) or self._input.held(Key.D)
        if (not side and not down) or self._input.held(Key.W):
            direction = MoveDirection.NEUTRAL
        elif down:
            direction = MoveDirection.DOWN
        else:
            direction = MoveDirection.SIDE
        return MOVE_BY_STATE[CompactMoveState(self.is_on_floor(), heavy, direction)]

    def start_frame(self) -> None:
        self._damage_taken_this_frame = 0

    def apply_action(self, action: np.ndarray) -> None:
        self._cur_action = action
        self._input.update(action)

    @override
    def physics_process(self) -> None:
        new_state = self._state.physics_process()
        self._hurtbox.move_to(self._body.position)
        self._body.velocity = (
            self._body.velocity.x + self._damage_velocity[0] + self._target_vel[0],
            self._body.velocity.y + self._damage_velocity[1] + self._target_vel[1],
        )

        if new_state is not None:
            new_state.reset(self._state)
            self._state.exit()
            self._last_transition = f"{type(self._state).__name__} -> {type(new_state).__name__}"

            self._state = new_state
            self._state.enter()

        self._prev_x = self._body.position.x
        self._damage_velocity = (0, 0)
        self._target_vel = (0, 0)

    def debug_entry(self) -> dict[str, object]:
        """The state transition and move shown in the video overlay for this frame."""
        entry: dict[str, object] = {"transition": self._last_transition}
        if isinstance(self._state, AttackState):
            entry["move_type"] = self._state.move_type
        return entry
