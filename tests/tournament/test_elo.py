import pytest

from ai2.tournament import elo_update, expected_score


def test_equal_ratings_win_moves_half_k() -> None:
    assert elo_update(1000, 1000, 1) == (1016, 984)


def test_draw_between_equals_changes_nothing() -> None:
    assert elo_update(1200, 1200, 0.5) == (1200, 1200)


def test_upset_pays_more_than_expected_win() -> None:
    underdog_gain = elo_update(1000, 1400, 1)[0] - 1000
    favourite_gain = elo_update(1400, 1000, 1)[0] - 1400
    assert underdog_gain > favourite_gain > 0


def test_expected_scores_sum_to_one_and_follow_400_point_rule() -> None:
    assert expected_score(1400, 1000) + expected_score(1000, 1400) == pytest.approx(1)
    assert expected_score(1400, 1000) == pytest.approx(10 / 11)


@pytest.mark.parametrize("score", [0, 0.5, 1])
@pytest.mark.parametrize(("r1", "r2"), [(1000, 1000), (800, 1500), (2000, 1)])
def test_update_is_zero_sum(score: float, r1: float, r2: float) -> None:
    new_1, new_2 = elo_update(r1, r2, score)
    assert new_1 + new_2 == pytest.approx(r1 + r2)


def test_update_is_symmetric_under_swapping_players() -> None:
    new_1, new_2 = elo_update(1100, 1300, 1)
    swapped_2, swapped_1 = elo_update(1300, 1100, 0)
    assert (new_1, new_2) == pytest.approx((swapped_1, swapped_2))
