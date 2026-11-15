from dataclasses import dataclass
from pathlib import Path

from ai2.game import MatchStats
from ai2.tournament.elo import elo_update
from ai2.tournament.errors import Side
from ai2.tournament.guard import load_submission
from ai2.tournament.match_runner import MatchPlayer, MatchSpec, play_match

BATTLE_SECONDS = 300


@dataclass(frozen=True)
class BattleResult:
    stats: MatchStats
    new_rating_1: float
    new_rating_2: float
    video_path: Path | None
    seed: int | None


class BattlePipeline:
    """Plays two submissions against each other and rates the result."""

    def __init__(self, play_match: MatchPlayer = play_match, seconds: int = BATTLE_SECONDS) -> None:
        self._play_match = play_match
        self._seconds = seconds

    def run(
        self,
        agent_path_1: Path,
        agent_path_2: Path,
        rating_1: float,
        rating_2: float,
        video_path: Path | None = None,
        *,
        seed: int | None = None,
        names: tuple[str, str] = ("Agent 1", "Agent 2"),
    ) -> BattleResult:
        """Raises `AgentFailureError` naming the side that failed, which a caller can score as a forfeit.

        If both submissions fail to load, side one is reported. The same `seed` replays the same match.
        """
        agent_1 = load_submission(agent_path_1, Side.ONE)
        agent_2 = load_submission(agent_path_2, Side.TWO)
        stats = self._play_match(agent_1, agent_2, MatchSpec(self._seconds, video_path, names, seed))
        new_rating_1, new_rating_2 = elo_update(rating_1, rating_2, stats.player1_result.value)
        recorded = video_path if video_path is not None and video_path.exists() else None
        return BattleResult(stats, new_rating_1, new_rating_2, recorded, seed)
