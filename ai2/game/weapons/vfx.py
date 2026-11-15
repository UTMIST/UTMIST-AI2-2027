from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, override

from ai2.game.rendering.animation import AnimationSprite2D
from ai2.game.world.game_object import GameObject

if TYPE_CHECKING:
    from pathlib import Path

    import pygame

    from ai2.game.rendering.camera import Camera


class VfxState(StrEnum):
    """Each value except HIDDEN is the name of an animation in the VFX folder."""

    HIDDEN = "hidden"
    SPAWN = "spawn"
    IDLE = "idle"


class SpawnerVFX(GameObject):
    """The effect shown at a weapon spawner: a spawn animation, then an idle loop until hidden."""

    def __init__(
        self,
        world_pos: Sequence[float],
        animation_folder: Path,
        scale: float = 1.0,
        flipped: bool = True,
    ) -> None:
        super().__init__()
        self._flipped = flipped
        self._world_pos: Sequence[float] = [float(world_pos[0]), float(world_pos[1])]
        self._state = VfxState.HIDDEN
        self._next_state: VfxState | None = None
        self._state_timer = 0

        self._anim = AnimationSprite2D(scale=scale, animation_folder=animation_folder)
        self._anim.load_animations()

    def animation_steps(self, anim_name: str) -> int:
        return self._anim.steps(anim_name)

    def move_to(self, world_pos: Sequence[float]) -> None:
        self._world_pos = world_pos

    def set_flipped(self, flipped: bool) -> None:
        self._flipped = flipped

    def show_spawn(self) -> None:
        self._state = VfxState.SPAWN
        self._next_state = VfxState.IDLE
        self._state_timer = self.animation_steps("spawn")
        self._anim.play("spawn")

    def hide(self) -> None:
        self._state = VfxState.HIDDEN

    def _advance_state(self) -> None:
        """Called when a one-shot animation ends (or is zero-length); idle loops and never advances."""
        if self._next_state is not None:
            self._state = self._next_state
            self._state_timer = 0
            self._next_state = None
            self._anim.play(self._state.value)

    @override
    def render(self, canvas: pygame.Surface, camera: Camera) -> None:
        if self._state == VfxState.HIDDEN:
            return

        if self._state_timer <= 0:
            self._advance_state()
        else:
            self._state_timer -= 1
            if self._state_timer == 0:
                self._advance_state()

        self._anim.process(self._world_pos)
        self._anim.render(canvas, camera, flipped=self._flipped)
