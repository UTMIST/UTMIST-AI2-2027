import numpy as np

from ai2.agents import BasedAgent, ClockworkAgent, ConstantAgent, RandomAgent
from ai2.game import KOState, StunState, WarehouseBrawl

JUMP, LEFT, RIGHT, ATTACK = "space", "a", "d", "j"


def pressed(env: WarehouseBrawl, action: np.ndarray) -> set[str]:
    return {key for key, index in env.act_helper.sections.items() if action[index] > 0.5}


def observation(env: WarehouseBrawl, pos: tuple[float, float], opp_pos: tuple[float, float]) -> np.ndarray:
    obs = env.obs_helper.zeros()
    start, _ = env.obs_helper.sections["player_pos"]
    obs[start : start + 2] = pos
    start, _ = env.obs_helper.sections["opponent_pos"]
    obs[start : start + 2] = opp_pos
    return obs


def bound(agent_cls: type, env: WarehouseBrawl, **kwargs: object):
    agent = agent_cls(**kwargs)
    agent.get_env_info(env)
    return agent


def test_constant_agent_never_presses_anything(env: WarehouseBrawl) -> None:
    action = bound(ConstantAgent, env).predict(env.obs_helper.zeros())
    assert action.shape == env.action_space.shape and not action.any()


def test_random_agent_returns_valid_actions(env: WarehouseBrawl) -> None:
    action = bound(RandomAgent, env).predict(env.obs_helper.zeros())
    assert env.action_space.contains(action)


def test_clockwork_agent_holds_each_step_for_its_duration(env: WarehouseBrawl) -> None:
    agent = bound(ClockworkAgent, env, action_sheet=[(2, [LEFT]), (1, [RIGHT, ATTACK])])
    played = [pressed(env, agent.predict(env.obs_helper.zeros())) for _ in range(5)]
    assert played == [{LEFT}, {LEFT}, {RIGHT, ATTACK}, {RIGHT, ATTACK}, {RIGHT, ATTACK}]


def test_based_agent_walks_toward_an_opponent_on_its_right(env: WarehouseBrawl) -> None:
    agent = bound(BasedAgent, env)
    assert RIGHT in pressed(env, agent.predict(observation(env, (0, 0), (3, 0))))


def test_based_agent_returns_to_stage_when_off_the_right_edge(env: WarehouseBrawl) -> None:
    agent = bound(BasedAgent, env)
    assert pressed(env, agent.predict(observation(env, (6, 0), (-3, 0)))) == {LEFT}


def test_based_agent_attacks_when_close_and_jumps_every_other_frame(env: WarehouseBrawl) -> None:
    agent = bound(BasedAgent, env)
    obs = observation(env, (0, 2), (0.5, 1.5))
    first = pressed(env, agent.predict(obs))
    second = pressed(env, agent.predict(obs))
    assert ATTACK in first and JUMP not in first
    assert {ATTACK, JUMP} <= second


def test_based_agent_stops_chasing_an_opponent_that_is_knocked_out_or_stunned(env: WarehouseBrawl) -> None:
    start, _ = env.obs_helper.sections["opponent_state"]
    for state in (KOState, StunState):
        obs = observation(env, (0, 0), (3, 0))
        obs[start] = state.observation_index
        assert pressed(env, bound(BasedAgent, env).predict(obs)) == set()
