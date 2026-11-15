import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ai2.agents import Agent, ConstantAgent
from ai2.game import MatchStats
from ai2.tournament.errors import AgentFailureError, Side
from ai2.tournament.guard import load_submission
from ai2.tournament.match_runner import MatchPlayer, MatchSpec, play_match

VALIDATION_SECONDS = 90

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    video_path: Path | None
    stats: MatchStats | None = None
    error: str | None = None


class ValidationPipeline:
    """Checks that a submission loads and survives a match against a passive opponent."""

    def __init__(
        self,
        play_match: MatchPlayer = play_match,
        opponent_factory: Callable[[], Agent] = ConstantAgent,
        seconds: int = VALIDATION_SECONDS,
    ) -> None:
        self._play_match = play_match
        self._opponent_factory = opponent_factory
        self._seconds = seconds

    def run(
        self, agent_path: Path, video_path: Path | None = None, *, seed: int | None = None
    ) -> ValidationResult:
        """Play the submission as player 1; its own failures give a failed result, other errors propagate."""
        spec = MatchSpec(self._seconds, video_path, seed=seed)
        try:
            agent = load_submission(agent_path, Side.ONE)
            stats = self._play_match(agent, self._opponent_factory(), spec)
        except AgentFailureError as error:
            logger.warning("validation of %s failed: %s", agent_path, error)
            return ValidationResult(passed=False, video_path=_existing(video_path), error=str(error))
        return ValidationResult(passed=True, video_path=_existing(video_path), stats=stats)


def _existing(video_path: Path | None) -> Path | None:
    """A match that fails before its first frame never creates the video."""
    return video_path if video_path is not None and video_path.exists() else None
