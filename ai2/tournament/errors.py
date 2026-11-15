from enum import Enum


class Side(Enum):
    """Which participant of a two-agent match; player 1 is `ONE`."""

    ONE = 1
    TWO = 2


class TournamentError(Exception):
    """Base class for failures a caller can report without a traceback."""


class AgentLoadError(TournamentError):
    """A submission file could not be imported or does not define a usable `SubmittedAgent`."""


class AgentFailureError(TournamentError):
    """A submission failed to load, construct or play, so `side` forfeits (`__cause__` has the original)."""

    def __init__(self, side: Side, reason: str) -> None:
        super().__init__(f"agent {side.value} failed: {reason}")
        self.side = side
        self.reason = reason


class BracketError(TournamentError):
    pass


class InvalidWinnerError(BracketError, ValueError):
    pass
