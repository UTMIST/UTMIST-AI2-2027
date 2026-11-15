from dataclasses import dataclass

from ai2.game.core.enums import Result


@dataclass
class PlayerStats:
    damage_taken: float
    damage_done: float
    lives_left: int


@dataclass
class MatchStats:
    match_time: float  # seconds
    player1: PlayerStats
    player2: PlayerStats
    player1_result: Result
