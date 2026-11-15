"""Turning a finished game into `MatchStats`."""

from ai2.game import MatchStats, PlayerStats, Result, WarehouseBrawl


def match_result(player_1: PlayerStats, player_2: PlayerStats) -> Result:
    """Player 1's result, decided by lives left."""
    if player_1.lives_left > player_2.lives_left:
        return Result.WIN
    if player_1.lives_left < player_2.lives_left:
        return Result.LOSS
    return Result.DRAW


def collect_match_stats(env: WarehouseBrawl, match_time: float) -> MatchStats:
    """Both players' stats and player 1's result for the game `env` has played so far."""
    player_1, player_2 = env.get_stats(0), env.get_stats(1)
    return MatchStats(
        match_time=match_time,
        player1=player_1,
        player2=player_2,
        player1_result=match_result(player_1, player_2),
    )
