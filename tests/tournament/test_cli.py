from pathlib import Path

from ai2.tournament.cli import main
from tests.tournament import submissions
from tests.tournament.submissions import write_submission


def test_validate_exit_code_tells_whether_the_submission_passed(tmp_path: Path) -> None:
    good = write_submission(tmp_path / "good", submissions.SCRIPTED)
    bad = write_submission(tmp_path / "bad", submissions.CRASHES_IN_PREDICT)
    video = tmp_path / "validate.mp4"

    assert main(["validate", "--agent", str(good), "--video", str(video), "--seconds", "1"]) == 0
    assert video.stat().st_size > 0
    assert main(["validate", "--agent", str(bad), "--seconds", "1", "--video", str(video)]) == 1


def test_battle_exit_code_tells_whether_it_was_played(tmp_path: Path) -> None:
    good = write_submission(tmp_path / "good", submissions.SCRIPTED)
    bad = write_submission(tmp_path / "bad", submissions.EXITS_IN_PREDICT)
    video = tmp_path / "battle.mp4"
    common = ["--seconds", "1", "--video", str(video), "--seed", "1"]

    assert main(["battle", "--agent1", str(good), "--agent2", str(good), *common]) == 0
    assert main(["battle", "--agent1", str(good), "--agent2", str(bad), *common]) == 1
