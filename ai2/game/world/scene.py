from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pygame

    from ai2.game.rendering.camera import Camera
    from ai2.game.world.game_object import GameObject


class Scene:
    """The game objects of a match, stepped and drawn in the order they were added."""

    def __init__(self) -> None:
        self._objects: list[GameObject] = []

    def add(self, game_object: GameObject) -> None:
        self._objects.append(game_object)

    def remove(self, game_object: GameObject) -> None:
        self._objects.remove(game_object)

    def physics_process(self) -> None:
        for game_object in self._objects:
            game_object.physics_process()

    def render(self, canvas: pygame.Surface, camera: Camera) -> None:
        for game_object in self._objects:
            game_object.render(canvas, camera)
