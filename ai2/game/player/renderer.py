from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import pygame

from ai2.game.assets import asset_path, load_image
from ai2.game.core.enums import Facing, WeaponType
from ai2.game.physics.capsule import move_data_to_world
from ai2.game.player.states.attack import AttackState
from ai2.game.rendering.animation import AnimationSprite2D
from ai2.game.rendering.hitbox_drawing import draw_capsule_outline
from ai2.game.rendering.sprites import draw_image

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pymunk

    from ai2.game.combat.hitbox import Hitbox
    from ai2.game.physics.capsule import CapsuleCollider
    from ai2.game.player.states.base import PlayerObjectState
    from ai2.game.rendering.camera import Camera

BODY_SPRITE_SCALE = 1.0
ATTACK_SPRITE_SCALE = 2.0
FOOT_MARKER_COLOR_AGENT_0 = (227, 138, 14)
FOOT_MARKER_COLOR_AGENT_1 = (18, 131, 201)
VISIBLE_WEAPONS = (WeaponType.HAMMER, WeaponType.SPEAR)
WEAPON_IMAGE_WIDTH = 1.4


class PlayerView(Protocol):
    """What the renderer reads from a player."""

    @property
    def agent_id(self) -> int: ...

    @property
    def body(self) -> pymunk.Body: ...

    @property
    def facing(self) -> Facing: ...

    @property
    def state(self) -> PlayerObjectState: ...

    @property
    def weapon(self) -> WeaponType: ...

    @property
    def hurtbox_collider(self) -> CapsuleCollider: ...

    @property
    def hitboxes_to_draw(self) -> Sequence[Hitbox]: ...

    def held_weapon_position(self) -> tuple[float, float]: ...


class PlayerRenderer:
    """Draws a player: body and attack sprites, hurtbox, active hitboxes and a held weapon."""

    def __init__(self, player: PlayerView) -> None:
        self._player = player
        self._body_sprite = AnimationSprite2D(BODY_SPRITE_SCALE, asset_path("sprites/player"))
        self._attack_sprite = AnimationSprite2D(ATTACK_SPRITE_SCALE, asset_path("sprites/attacks"))

    def render(self, canvas: pygame.Surface, camera: Camera) -> None:
        player = self._player
        body_animation, attack_animation = player.state.animations()
        self._attack_sprite.play(attack_animation)
        if body_animation is not None:
            self._body_sprite.play(body_animation)

        position = player.body.position
        self._body_sprite.process(position)
        self._attack_sprite.process(position)
        flipped = player.facing == Facing.LEFT
        self._body_sprite.render(canvas, camera, flipped=flipped)
        self._attack_sprite.render(canvas, camera, flipped=flipped)

        self._draw_hurtbox(canvas, camera)
        self._draw_hitboxes(canvas, camera)

        screen_pos = camera.to_screen((position[0], position[1] - 1))
        marker_color = FOOT_MARKER_COLOR_AGENT_0 if player.agent_id == 0 else FOOT_MARKER_COLOR_AGENT_1
        pygame.draw.circle(canvas, marker_color, screen_pos, camera.pixels_per_unit * 0.25)

        if not isinstance(player.state, AttackState) and player.weapon in VISIBLE_WEAPONS:
            draw_image(
                canvas,
                load_image(f"weapons/{player.weapon}.png"),
                player.held_weapon_position(),
                WEAPON_IMAGE_WIDTH,
                camera,
                flipped=flipped,
            )

    def _draw_hurtbox(self, canvas: pygame.Surface, camera: Camera) -> None:
        player = self._player
        collider = player.hurtbox_collider
        position = player.body.position
        # Upstream quirk kept for identical frames: the offset is the collider's world-space centre scaled
        # as if it were move data, so the outline sits slightly off the body.
        offset_x, offset_y = move_data_to_world(collider.center[0], collider.center[1])
        draw_capsule_outline(
            canvas,
            camera,
            (position[0] + offset_x, position[1] + offset_y),
            (collider.width, collider.height),
            player.state.hurtbox_color,
        )

    def _draw_hitboxes(self, canvas: pygame.Surface, camera: Camera) -> None:
        player = self._player
        position = player.body.position
        facing = int(player.facing)
        for hitbox in player.hitboxes_to_draw:
            offset = move_data_to_world(hitbox.x_offset, hitbox.y_offset)
            hitbox_pos = (position[0] + offset[0] * facing, position[1] + offset[1])
            draw_capsule_outline(canvas, camera, hitbox_pos, move_data_to_world(hitbox.width, hitbox.height))
