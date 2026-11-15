from pathlib import Path

import imageio.v3 as iio
import numpy as np

from ai2.agents import ConstantAgent
from ai2.game import WarehouseBrawl
from ai2.match import VideoRecorder, run_match


def test_recorder_writes_a_readable_h264_file_with_rotated_frames(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    frame = np.zeros((48, 64, 3), dtype=np.uint8)  # (width, height) as the engine renders
    frame[:24] = 255

    with VideoRecorder(path) as recorder:
        for _ in range(5):
            recorder.write_frame(frame)

    assert path.stat().st_size > 0
    frames = iio.imread(path)
    assert frames.shape == (5, 64, 48, 3)
    assert iio.immeta(path)["codec"] == "h264"
    assert iio.immeta(path)["fps"] == 30


def test_a_recorder_that_never_gets_a_frame_leaves_no_file(tmp_path: Path) -> None:
    path = tmp_path / "out.mp4"
    with VideoRecorder(path):
        pass
    assert not path.exists()


def test_run_match_records_one_frame_per_step(tmp_path: Path) -> None:
    path = tmp_path / "match.mp4"
    env = WarehouseBrawl()
    env.reset()
    idle = env.act_helper.zeros()
    env.step({0: idle, 1: idle})  # the overlay needs one step's log before the first render
    width, height, _ = np.asarray(env.render()).shape

    run_match(ConstantAgent(), ConstantAgent(), max_timesteps=8, video_path=path)

    frames = iio.imread(path)
    assert frames.shape == (8, height, width, 3)
