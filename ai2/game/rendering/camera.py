from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
import pygame

from ai2.game.assets import load_image
from ai2.game.core.enums import CameraResolution
from ai2.game.rendering.debug_overlay import DebugOverlay
from ai2.game.rendering.key_icon_panel import KeyIconPanel
from ai2.game.rendering.ui import Fighter, UIHandler

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# (height, width) in pixels.
RESOLUTION_SIZES: dict[CameraResolution, tuple[int, int]] = {
    CameraResolution.LOW: (480, 720),
    CameraResolution.MEDIUM: (720, 1280),
    CameraResolution.HIGH: (1080, 1920),
}

SCREEN_WIDTH_TILES = 29.8
ZOOM = 2.0


class Drawable(Protocol):
    """Something the camera asks to draw itself onto the frame."""

    def render(self, canvas: pygame.Surface, camera: Camera) -> None: ...


class CameraEnv(Protocol):
    """What the camera reads from the environment it renders."""

    @property
    def resolution(self) -> CameraResolution: ...

    @property
    def scene(self) -> Drawable: ...

    @property
    def players(self) -> Sequence[Fighter]: ...

    @property
    def agent_1_name(self) -> str: ...

    @property
    def agent_2_name(self) -> str: ...

    @property
    def steps(self) -> int: ...

    @property
    def logger(self) -> Sequence[Mapping[str, object]]: ...

    @property
    def cur_action(self) -> Mapping[int, np.ndarray] | None:
        """The last step's action per agent; None before the first step."""


class Camera:
    """Converts game coordinates to pixels and draws a frame of the environment."""

    _background: pygame.Surface
    _ui: UIHandler
    _key_panels: tuple[KeyIconPanel, KeyIconPanel]

    def __init__(self) -> None:
        self._window_height, self._window_width = RESOLUTION_SIZES[CameraResolution.LOW]
        self._pixels_per_tile = 0.0
        self._overlay = DebugOverlay()
        self._rendering = False
        self._owns_pygame = False

    def _scale_background(self, resolution: CameraResolution) -> None:
        window_height, window_width = RESOLUTION_SIZES[resolution]
        image = load_image("map/background.png")

        scale_factor = max(window_width / image.get_width(), window_height / image.get_height())
        size = (int(image.get_width() * scale_factor), int(image.get_height() * scale_factor))
        self._background = pygame.transform.scale(image, size)

    def reset(self, env: CameraEnv) -> None:
        self._window_height, self._window_width = RESOLUTION_SIZES[env.resolution]
        self._pixels_per_tile = self._window_width // SCREEN_WIDTH_TILES
        self._scale_background(env.resolution)

    @property
    def pixels_per_unit(self) -> float:
        return self._pixels_per_tile * ZOOM

    def to_screen(self, point: Sequence[float]) -> tuple[float, float]:
        """Game position to pixel position (the camera is fixed at the origin)."""
        x, y = point
        scale = self.pixels_per_unit
        return self._window_width / 2 + x * scale, self._window_height / 2 + y * scale

    def get_frame(self, env: CameraEnv) -> np.ndarray:
        """Draw the environment as an RGB array of shape (width, height, 3)."""
        if not self._rendering:
            self._setup_render()
            self._rendering = True

        canvas = pygame.Surface((self._window_width, self._window_height))
        canvas.blit(self._background, (0, 0))

        env.scene.render(canvas, self)

        self._overlay.draw(canvas, env.steps, env.logger)
        self._ui.render(canvas, env.players, (env.agent_1_name, env.agent_2_name))

        cur_action = env.cur_action
        if cur_action is not None:
            for agent, panel in enumerate(self._key_panels):
                panel.draw(canvas, cur_action[agent])

        return pygame.surfarray.array3d(canvas)

    def close(self) -> None:
        """Shut pygame down only if rendering started it, so another window or env keeps its display."""
        if self._owns_pygame:
            pygame.quit()
            self._owns_pygame = False
            self._rendering = False

    def _setup_render(self) -> None:
        self._owns_pygame = not pygame.get_init()
        pygame.init()

        self._ui = UIHandler(self._window_width)
        self._key_panels = (
            KeyIconPanel(side="left", edge_percentage=0.22, width_percentage=0.12, height_percentage=0.08),
            KeyIconPanel(side="right", edge_percentage=0.78, width_percentage=0.12, height_percentage=0.08),
        )
