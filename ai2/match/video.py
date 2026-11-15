"""Writing match frames to an H.264 mp4."""

from pathlib import Path
from types import TracebackType
from typing import Self

import imageio
import numpy as np
from imageio.core.format import Format

from ai2.game import FPS

FFMPEG_PARAMS = ["-preset", "fast", "-crf", "20"]


class VideoRecorder:
    """Context manager that appends rendered frames to `path` (yuv420p, 30 fps, crf 20).

    The file is created by the first frame, so a match that fails before it leaves nothing behind.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._writer: Format.Writer | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._writer is not None:
            self._writer.close()

    def write_frame(self, frame: np.ndarray) -> None:
        """Add a frame as returned by `WarehouseBrawl.render()` (rotated upright and mirrored here)."""
        if self._writer is None:
            self._writer = self._open_writer()
        self._writer.append_data(np.fliplr(np.rot90(frame, k=-1)))

    def _open_writer(self) -> Format.Writer:
        # macro_block_size=2 only enforces the even sizes yuv420p needs; larger values would resize frames.
        return imageio.get_writer(
            self._path,
            format="FFMPEG",
            fps=FPS,
            codec="libx264",
            pixelformat="yuv420p",
            quality=None,
            macro_block_size=2,
            ffmpeg_params=FFMPEG_PARAMS,
        )
