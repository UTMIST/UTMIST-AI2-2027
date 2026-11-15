from functools import cache
from pathlib import Path

import pygame

ASSETS_DIR = Path(__file__).parent / "assets"
SOUNDTRACK_PATH = ASSETS_DIR / "audio" / "soundtrack.mp3"


def asset_path(relative: str) -> Path:
    return ASSETS_DIR / relative


@cache
def load_image(relative: str) -> pygame.Surface:
    """Load an image once; the returned surface is shared, so callers must not draw on it."""
    return pygame.image.load(str(asset_path(relative)))
