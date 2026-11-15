import random

import numpy as np
import pytest

from ai2.game import AgentLabel, DodgeState, InAirState, KOState, SignalName, WarehouseBrawl
from ai2.game.player.states.ground import KO_FRAMES

AIRBORNE_POSITION = (0, -3)


@pytest.fixture
def env() -> WarehouseBrawl:
    random.seed(0)
    return WarehouseBrawl()


def _step(env: WarehouseBrawl, *keys: str) -> None:
    pressed: np.ndarray = env.act_helper.press_keys(list(keys)) if keys else env.act_helper.zeros()
    env.step({0: pressed, 1: env.act_helper.zeros()})


def test_knockout_costs_one_stock_signals_once_and_respawns_after_the_ko_frames(env: WarehouseBrawl) -> None:
    knockouts: list[AgentLabel] = []
    env.signal(SignalName.KNOCKOUT).connect(lambda _env, agent: knockouts.append(agent))
    player = env.players[0]
    start = tuple(player.body.position)
    player.body.position = (50, 0)

    _step(env)

    assert isinstance(player.state, KOState)
    assert (player.stocks, knockouts) == (2, [AgentLabel.PLAYER])

    for _ in range(KO_FRAMES):
        _step(env)

    assert type(player.state) is InAirState
    assert (player.state.jumps_left, player.state.recoveries_left) == (0, 0)
    assert (player.stocks, len(knockouts)) == (2, 1)
    assert tuple(player.body.position) != (50, 0)
    assert abs(player.body.position.x) == pytest.approx(abs(start[0]), abs=1)


def test_a_second_air_dodge_is_blocked_while_the_cooldown_runs(env: WarehouseBrawl) -> None:
    player = env.players[0]
    player.body.position = AIRBORNE_POSITION

    _step(env, "l")
    assert isinstance(player.state, DodgeState)

    while isinstance(player.state, DodgeState):
        _step(env)
    assert type(player.state) is InAirState

    _step(env, "l")
    assert not isinstance(player.state, DodgeState)
