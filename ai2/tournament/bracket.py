from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain, combinations

from ai2.tournament.errors import BracketError, InvalidWinnerError


@dataclass(eq=False)
class _Slot[T]:
    """A place in a match whose competitor is filled in once the feeding match is decided."""

    competitor: T | None = None

    @property
    def is_resolved(self) -> bool:
        return self.competitor is not None


class Match[T]:
    def __init__(self, left: _Slot[T], right: _Slot[T]) -> None:
        self._left = left
        self._right = right
        self._winner: _Slot[T] = _Slot()
        self._loser: _Slot[T] = _Slot()

    def __repr__(self) -> str:
        return f"<Match {self._left.competitor} vs {self._right.competitor} winner={self._winner.competitor}>"

    @property
    def winner_slot(self) -> _Slot[T]:
        """Where the winner advances to; lets the bracket feed it into a later match."""
        return self._winner

    @property
    def loser_slot(self) -> _Slot[T]:
        return self._loser

    @property
    def winner(self) -> T | None:
        return self._winner.competitor

    @property
    def loser(self) -> T | None:
        return self._loser.competitor

    @property
    def competitors(self) -> tuple[T | None, T | None]:
        return self._left.competitor, self._right.competitor

    @property
    def is_ready(self) -> bool:
        """Both competitors are known and no winner has been recorded."""
        return self._left.is_resolved and self._right.is_resolved and not self._winner.is_resolved

    def set_winner(self, competitor: T) -> None:
        if not self.is_ready:
            raise InvalidWinnerError(f"{self!r} is not waiting for a result")
        left, right = self.competitors
        if competitor == left:
            loser = right
        elif competitor == right:
            loser = left
        else:
            raise InvalidWinnerError(f"{competitor!r} is not playing in {self!r}")
        self._winner.competitor = competitor
        self._loser.competitor = loser


class Tournament[T]:
    """Double-elimination bracket over unique competitors ordered by seed (best first).

    With `bracket_reset_finals` a second final is played unless the winners-bracket
    finalist wins the first one, in which case it is resolved automatically.
    """

    def __init__(self, competitors: Sequence[T], bracket_reset_finals: bool = True) -> None:
        if len(competitors) < 2:
            raise ValueError("a tournament needs at least two competitors")
        if any(first == second for first, second in combinations(competitors, 2)):
            raise ValueError("competitors must be unique")
        self._matches: list[Match[T]] = []
        winners_champion, losers_by_round = self._build_winners_bracket(competitors)
        had_byes = len(competitors) & (len(competitors) - 1) != 0
        losers_champion = self._build_losers_bracket(self._losers_entry_slots(losers_by_round, had_byes))
        self._finals = self._add_match(winners_champion, losers_champion)
        self._reset_match: Match[T] | None = None
        self._champion = self._finals.winner_slot
        if bracket_reset_finals:
            self._reset_match = self._add_match(self._finals.winner_slot, self._finals.loser_slot)
            self._champion = self._reset_match.winner_slot

    def __repr__(self) -> str:
        return f"<Tournament matches={len(self._matches)} champion={self._champion.competitor}>"

    @property
    def matches(self) -> tuple[Match[T], ...]:
        return tuple(self._matches)

    @property
    def active_matches(self) -> list[Match[T]]:
        return [match for match in self._matches if match.is_ready]

    @property
    def champion(self) -> T | None:
        """The winner once no match is left to play, otherwise None."""
        return None if self.active_matches else self._champion.competitor

    def active_matches_for(self, competitor: T) -> list[Match[T]]:
        return [match for match in self.active_matches if competitor in match.competitors]

    def add_win(self, match: Match[T], competitor: T) -> None:
        if match not in self._matches:
            raise BracketError("match does not belong to this tournament")
        match.set_winner(competitor)
        if match is self._finals and self._reset_match is not None:
            champion = self._finals.winner
            if champion is not None and champion == self._finals.competitors[0]:
                self._reset_match.set_winner(champion)

    def _add_match(self, left: _Slot[T], right: _Slot[T]) -> Match[T]:
        match = Match(left, right)
        self._matches.append(match)
        return match

    def _pair_off(self, participants: list[_Slot[T]]) -> tuple[list[_Slot[T]], list[_Slot[T]]]:
        """Play best-vs-worst pairings; returns (advancing, eliminated). Missing opponents are byes."""
        size = 1 << (len(participants) - 1).bit_length()
        half = size // 2
        padded: list[_Slot[T] | None] = [*participants, *[None] * (size - len(participants))]
        advancing: list[_Slot[T]] = []
        eliminated: list[_Slot[T]] = []
        for top, bottom in zip(padded[:half], reversed(padded[half:]), strict=True):
            if top is None:
                raise BracketError("bye drawn against the top half")
            if bottom is None:
                advancing.append(top)
                continue
            match = self._add_match(top, bottom)
            advancing.append(match.winner_slot)
            eliminated.append(match.loser_slot)
        return advancing, eliminated

    def _build_winners_bracket(self, competitors: Sequence[T]) -> tuple[_Slot[T], list[list[_Slot[T]]]]:
        remaining = [_Slot(competitor) for competitor in competitors]
        losers_by_round: list[list[_Slot[T]]] = []
        while len(remaining) > 1:
            remaining, eliminated = self._pair_off(remaining)
            if eliminated:
                losers_by_round.append(eliminated)
        return remaining[0], losers_by_round

    @staticmethod
    def _losers_entry_slots(losers_by_round: list[list[_Slot[T]]], had_byes: bool) -> list[list[_Slot[T]]]:
        """Lay out where winners-bracket losers drop in, one drop-in round per two losers rounds."""
        if had_byes and len(losers_by_round) > 1:
            losers_by_round = [losers_by_round[1] + losers_by_round[0], *losers_by_round[2:]]
        first, *later = losers_by_round
        slots = [first, *chain.from_iterable([drop_in, []] for drop_in in later)]
        for index in range(0, len(slots), 4):
            slots[index].reverse()
        return slots

    def _build_losers_bracket(self, slots: list[list[_Slot[T]]]) -> _Slot[T]:
        """Each slot's survivors feed the next slot, which may append more rounds as it fills."""
        champion: _Slot[T] | None = None
        index = 0
        while index < len(slots):
            survivors = slots[index]
            if len(survivors) > 1:
                survivors, _ = self._pair_off(survivors)
                if index + 1 == len(slots):
                    slots.append(survivors)
                else:
                    slots[index + 1].extend(survivors)
            elif index + 1 < len(slots):
                slots[index + 1].extend(survivors)
            if len(survivors) == 1:
                champion = survivors[0]
            index += 1
        if champion is None:
            raise BracketError("losers bracket produced no finalist")
        return champion
