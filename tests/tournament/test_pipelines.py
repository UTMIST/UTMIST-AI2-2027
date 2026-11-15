from pathlib import Path

import pytest

from ai2.game import MatchStats, PlayerStats, Result
from ai2.tournament import (
    AgentFailureError,
    BattlePipeline,
    MatchSpec,
    Side,
    ValidationPipeline,
    elo_update,
)
from tests.tournament import submissions
from tests.tournament.submissions import write_submission


class FakeMatch:
    """A MatchPlayer that records its call instead of playing."""

    def __init__(self, result: Result = Result.WIN, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.specs: list[MatchSpec] = []

    def __call__(self, agent_1: object, agent_2: object, spec: MatchSpec) -> MatchStats:
        self.specs.append(spec)
        if self.error:
            raise self.error
        player = PlayerStats(damage_taken=0, damage_done=0, lives_left=3)
        return MatchStats(match_time=spec.seconds, player1=player, player2=player, player1_result=self.result)


@pytest.fixture
def good(tmp_path: Path) -> Path:
    return write_submission(tmp_path / "alice", submissions.SCRIPTED)


def test_validation_passes_a_real_submission_and_records_the_video(good: Path, tmp_path: Path) -> None:
    result = ValidationPipeline(seconds=1).run(good, tmp_path / "validate.mp4")

    assert result.passed and result.error is None
    assert result.stats is not None and result.stats.match_time == pytest.approx(1.0)
    assert (tmp_path / "validate.mp4").stat().st_size > 0


def test_validation_plays_the_configured_length_with_the_requested_seed(good: Path) -> None:
    play = FakeMatch()
    ValidationPipeline(play, seconds=42).run(good, seed=5)
    assert [(spec.seconds, spec.seed, spec.video_path) for spec in play.specs] == [(42, 5, None)]


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (submissions.CRASHES_IN_PREDICT, "predict boom"),
        (submissions.EXITS_IN_PREDICT, "SystemExit"),
        (submissions.RETURNS_WRONG_SHAPE, "invalid action"),
        (submissions.RETURNS_STRINGS, "predict failed"),
        (submissions.RETURNS_NAN, "invalid action"),
        (submissions.CRASHES_IN_RESET, "reset boom"),
        (submissions.CRASHES_IN_INIT, "init boom"),
        (submissions.CRASHES_WHEN_BOUND, "bind boom"),
        (submissions.FAILS_ON_IMPORT, "import boom"),
        (submissions.EXITS_ON_IMPORT, "SystemExit"),
        (submissions.NOT_AN_AGENT, "subclass of Agent"),
    ],
)
def test_validation_fails_with_the_reason_when_the_submission_misbehaves(
    tmp_path: Path, source: str, reason: str
) -> None:
    result = ValidationPipeline(seconds=1).run(write_submission(tmp_path / "bad", source))

    assert not result.passed and result.stats is None
    assert reason in (result.error or "")


def test_validation_fails_when_the_file_is_missing(tmp_path: Path) -> None:
    play = FakeMatch()
    result = ValidationPipeline(play).run(tmp_path / "missing.py")
    assert not result.passed and play.specs == []


def test_errors_that_are_not_the_submissions_fault_are_not_reported_as_failed_validation(good: Path) -> None:
    with pytest.raises(RuntimeError, match="encoder died"):
        ValidationPipeline(FakeMatch(error=RuntimeError("encoder died"))).run(good)


@pytest.mark.parametrize(("outcome", "score"), [(Result.WIN, 1), (Result.LOSS, 0), (Result.DRAW, 0.5)])
def test_battle_returns_elo_computed_from_match_result(
    outcome: Result, score: float, good: Path, tmp_path: Path
) -> None:
    play = FakeMatch(outcome)
    (tmp_path / "battle.mp4").touch()
    result = BattlePipeline(play).run(good, good, 1000, 1200, tmp_path / "battle.mp4", seed=11)

    assert (result.new_rating_1, result.new_rating_2) == elo_update(1000, 1200, score)
    assert (play.specs[0].seconds, play.specs[0].seed) == (300, 11)
    assert (result.video_path, result.seed) == (tmp_path / "battle.mp4", 11)


def test_the_same_seed_replays_the_same_battle(tmp_path: Path) -> None:
    based = write_submission(
        tmp_path / "based",
        "from ai2.agents import BasedAgent\n\nclass SubmittedAgent(BasedAgent):\n    pass\n",
    )
    clockwork = write_submission(
        tmp_path / "clock",
        "from ai2.agents import ClockworkAgent\n\nclass SubmittedAgent(ClockworkAgent):\n    pass\n",
    )
    battle = BattlePipeline(seconds=10)

    first = battle.run(based, clockwork, 1000, 1000, seed=7)
    again = battle.run(based, clockwork, 1000, 1000, seed=7)

    assert first == again


@pytest.mark.parametrize(
    ("source", "side"),
    [
        (submissions.CRASHES_IN_PREDICT, Side.TWO),
        (submissions.CRASHES_IN_INIT, Side.TWO),
        (submissions.CRASHES_WHEN_BOUND, Side.TWO),
        (submissions.FAILS_ON_IMPORT, Side.TWO),
    ],
)
def test_a_failing_second_agent_is_named_so_it_can_forfeit(
    good: Path, tmp_path: Path, source: str, side: Side
) -> None:
    bad = write_submission(tmp_path / "bad", source)
    with pytest.raises(AgentFailureError) as failure:
        BattlePipeline(seconds=1).run(good, bad, 1000, 1000)
    assert failure.value.side is side


def test_a_failing_first_agent_is_named_and_a_double_failure_reports_side_one(
    good: Path, tmp_path: Path
) -> None:
    bad = write_submission(tmp_path / "bad", submissions.CRASHES_IN_PREDICT)
    with pytest.raises(AgentFailureError) as first:
        BattlePipeline(seconds=1).run(bad, good, 1000, 1000)
    assert first.value.side is Side.ONE and "predict boom" in str(first.value)

    worse = write_submission(tmp_path / "worse", submissions.FAILS_ON_IMPORT)
    with pytest.raises(AgentFailureError) as both:
        BattlePipeline(play_match=FakeMatch()).run(worse, worse, 1000, 1000)
    assert both.value.side is Side.ONE


def test_a_load_failure_stops_the_battle_before_it_is_played(good: Path, tmp_path: Path) -> None:
    play = FakeMatch()
    with pytest.raises(AgentFailureError):
        BattlePipeline(play).run(good, tmp_path / "missing.py", 1000, 1000)
    assert play.specs == []


def test_a_video_that_was_never_written_is_not_reported(good: Path, tmp_path: Path) -> None:
    video = tmp_path / "never.mp4"
    assert ValidationPipeline(FakeMatch()).run(good, video).video_path is None
    assert BattlePipeline(FakeMatch()).run(good, good, 1000, 1000, video).video_path is None
