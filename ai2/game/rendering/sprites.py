from collections.abc import Sequence

import pygame

from ai2.game.rendering.camera import Camera


def draw_image(
    canvas: pygame.Surface,
    image: pygame.Surface,
    pos: Sequence[float],
    desired_width: float,
    camera: Camera,
    *,
    flipped: bool = False,
) -> None:
    """Blit ``image`` centred on game position ``pos``, scaled to ``desired_width`` game units."""
    screen_x, screen_y = camera.to_screen(pos)
    screen_width = int(desired_width * camera.pixels_per_unit)
    aspect_ratio = image.get_height() / image.get_width()
    screen_height = int(screen_width * aspect_ratio)

    scaled = pygame.transform.scale(image, (screen_width, screen_height))
    if flipped:
        scaled = pygame.transform.flip(scaled, True, False)

    canvas.blit(scaled, (screen_x - screen_width // 2, screen_y - screen_height // 2))
