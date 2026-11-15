from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import pygame
from PIL import Image, ImageSequence

from ai2.game.constants import FPS
from ai2.game.rendering.sprites import draw_image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ai2.game.rendering.camera import Camera

logger = logging.getLogger(__name__)

DEFAULT_GIF_FRAME_MS = 100
DEFAULT_WIDTH = 1.4
# Drawn width in sprite-scale units, for animations that differ from the default.
ANIMATION_WIDTHS: dict[str, float] = {
    "unarmednsig_paper": 1.6,
    "unarmednsig_rock": 1.6,
    "unarmednsig_scissors": 1.6,
    "unarmedrecovery": 1.0,
    "unarmeddlight": 1.2,
    "hammerslight": 2.3 / 1.5,
    "hammernlight": 2.3 / 1.5,
    "hammerdlight": 1.8 / 1.5,
    "hammersair": 1.8 / 1.5,
    "hammerdair": 1.8 / 1.5,
    "hammernair": 2.1 / 1.5,
    "hammergp": 2.1 / 1.5,
}


@dataclass(frozen=True)
class Animation:
    frames: tuple[pygame.Surface, ...]
    frames_per_step: tuple[int, ...]  # env steps each frame is shown for


@cache
def _load_gif(file_path: Path) -> Animation:
    """Decode a GIF once; the shared frames are only ever scaled into new surfaces."""
    frames: list[pygame.Surface] = []
    frames_per_step: list[int] = []
    with Image.open(file_path) as gif:
        for frame in ImageSequence.Iterator(gif):
            frames.append(pygame.image.fromstring(frame.convert("RGBA").tobytes(), frame.size, "RGBA"))
            duration = frame.info.get("duration", DEFAULT_GIF_FRAME_MS)
            frames_per_step.append(max(1, round((duration / 1000) * FPS)))
    return Animation(tuple(frames), tuple(frames_per_step))


class AnimationSprite2D:
    """Plays one of the GIF animations found in a folder, advancing one step per environment frame."""

    def __init__(self, scale: float, animation_folder: Path) -> None:
        self._scale = scale
        self._animations: dict[str, Animation] = {}
        self._current_frame_index = 0
        self._frame_timer = 0
        self._animation_folder = animation_folder
        self._current_animation: str | None = None
        self._current_width = DEFAULT_WIDTH
        self._frames: tuple[pygame.Surface, ...] = ()
        self._frames_per_step: tuple[int, ...] = ()
        self._position: Sequence[float] = (0.0, 0.0)
        # Players load lazily on their first render, so a play() before that render finds no animations and is
        # ignored; pixel output depends on it.
        self._loaded = False

    def load_animations(self) -> None:
        """Load every GIF under the folder (one level of subfolders), keyed by file stem."""
        self._loaded = True
        folder = self._animation_folder
        if not folder.exists():
            logger.warning("Assets folder %s not found", folder)
            return

        for entry in folder.iterdir():
            if entry.is_dir():
                for file in sorted(entry.iterdir()):
                    self._animations[file.stem] = _load_gif(file)
            else:
                self._animations[entry.stem] = _load_gif(entry)

    def steps(self, animation_name: str) -> int:
        """Environment frames one pass of the named animation takes; 0 if it does not exist."""
        animation = self._animations.get(animation_name)
        return int(sum(animation.frames_per_step)) if animation else 0

    def play(self, animation_name: str | None) -> None:
        """Start the named animation from its first frame; ``None`` stops drawing."""
        if animation_name is None:
            self._current_animation = None
            return
        if animation_name in self._animations and self._current_animation != animation_name:
            animation = self._animations[animation_name]
            self._current_animation = animation_name
            self._frames = animation.frames
            self._frames_per_step = animation.frames_per_step
            self._current_width = ANIMATION_WIDTHS.get(animation_name, DEFAULT_WIDTH)
            self._frame_timer = 0
            self._current_frame_index = 0

    def process(self, position: Sequence[float]) -> None:
        self._position = position
        if self._current_animation is None:
            return
        self._frame_timer += 1
        if self._frame_timer >= self._frames_per_step[self._current_frame_index]:
            self._frame_timer = 0
            self._current_frame_index += 1
            if self._current_frame_index >= len(self._frames):
                self._current_frame_index = 0

    def render(self, canvas: pygame.Surface, camera: Camera, flipped: bool = False) -> None:
        if not self._loaded:
            self.load_animations()
        if self._current_animation is None:
            return
        draw_image(
            canvas,
            self._frames[self._current_frame_index],
            self._position,
            self._scale * self._current_width,
            camera,
            flipped=flipped,
        )
