import pygame

from ai2.game.rendering.camera import Camera


class GameObject:
    """Anything the scene steps every frame and draws."""

    def render(self, canvas: pygame.Surface, camera: Camera) -> None:
        pass

    def physics_process(self) -> None:
        pass
