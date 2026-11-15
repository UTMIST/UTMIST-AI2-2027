DEFAULT_RATING = 1000
K_FACTOR = 32
RATING_SCALE = 400


def expected_score(rating: float, opponent_rating: float) -> float:
    return 1 / (1 + 10 ** ((opponent_rating - rating) / RATING_SCALE))


def elo_update(rating_1: float, rating_2: float, score_1: float, k: float = K_FACTOR) -> tuple[float, float]:
    """Return both new ratings; `score_1` is 1 if player 1 won, 0 if it lost, 0.5 for a draw."""
    new_rating_1 = rating_1 + k * (score_1 - expected_score(rating_1, rating_2))
    new_rating_2 = rating_2 + k * ((1 - score_1) - expected_score(rating_2, rating_1))
    return new_rating_1, new_rating_2
