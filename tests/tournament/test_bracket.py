import pytest

from ai2.tournament import BracketError, InvalidWinnerError, Tournament
from tests.tournament.bracket_expectations import FAV_RESET, RIGHT_NO_RESET, RIGHT_RESET, UPSET_RESET

RULES = {
    "fav": min,
    "upset": max,
    "right": lambda _left, right: right,
}


def play_out(count: int, rule: str, reset: bool) -> tuple[str, int | None]:
    tournament = Tournament(list(range(count)), bracket_reset_finals=reset)
    played = []
    while active := tournament.active_matches:
        match = active[0]
        left, right = match.competitors
        winner = RULES[rule](left, right)
        tournament.add_win(match, winner)
        played.append(f"{left}-{right}>{winner}")
    return " ".join(played), tournament.champion


@pytest.mark.parametrize(
    ("rule", "reset", "expected"),
    [
        ("fav", True, FAV_RESET),
        ("upset", True, UPSET_RESET),
        ("right", True, RIGHT_RESET),
        ("right", False, RIGHT_NO_RESET),
    ],
)
def test_match_sequences_match_original_implementation(rule, reset, expected) -> None:
    for count, sequence in expected.items():
        played, champion = play_out(count, rule, reset)
        assert played == sequence.strip(), count
        assert champion == int(sequence.split(">")[-1])


def test_bracket_reset_is_resolved_automatically_when_winners_finalist_wins() -> None:
    tournament = Tournament(["a", "b"])
    while tournament.active_matches:
        match = tournament.active_matches[0]
        tournament.add_win(match, match.competitors[0])
    assert tournament.champion == "a"
    assert len(tournament.matches) == 3


def test_rejects_competitor_not_in_match() -> None:
    tournament = Tournament(["a", "b", "c"])
    match = tournament.active_matches[0]
    with pytest.raises(InvalidWinnerError):
        tournament.add_win(match, "nobody")


def test_rejects_results_for_matches_not_ready_or_already_decided() -> None:
    tournament = Tournament(["a", "b", "c", "d"])
    not_ready = tournament.matches[-1]
    with pytest.raises(InvalidWinnerError):
        tournament.add_win(not_ready, "a")
    first = tournament.active_matches[0]
    tournament.add_win(first, first.competitors[0])
    with pytest.raises(InvalidWinnerError):
        tournament.add_win(first, first.competitors[1])


def test_rejects_foreign_match() -> None:
    foreign = Tournament(["a", "b"]).matches[0]
    with pytest.raises(BracketError):
        Tournament(["a", "b"]).add_win(foreign, "a")


def test_competitors_must_be_unique() -> None:
    with pytest.raises(ValueError, match="unique"):
        Tournament(["a", "b", "a"])


def test_needs_two_competitors_and_has_no_champion_while_playing() -> None:
    with pytest.raises(ValueError, match="two competitors"):
        Tournament(["solo"])
    tournament = Tournament(["a", "b"])
    assert tournament.champion is None
    assert tournament.active_matches_for("a") == tournament.active_matches
