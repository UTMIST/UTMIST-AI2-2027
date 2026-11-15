import numpy as np
import pytest

from ai2.game import AgentLabel, AttackState, WarehouseBrawl, WeaponType
from ai2.training import (
    RewardMode,
    damage_interaction_reward,
    danger_zone_reward,
    holding_too_many_keys_reward,
    in_state_reward,
    on_combo_reward,
    on_drop_reward,
    on_equip_reward,
    on_knockout_reward,
    on_win_reward,
)

PLAYER, OPPONENT = AgentLabel.PLAYER, AgentLabel.OPPONENT


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (RewardMode.ASYMMETRIC_OFFENSIVE, 140 / 140),
        (RewardMode.SYMMETRIC, (140 - 70) / 140),
        (RewardMode.ASYMMETRIC_DEFENSIVE, -70 / 140),
    ],
)
def test_damage_interaction_modes(env: WarehouseBrawl, mode: RewardMode, expected: float) -> None:
    env.player(PLAYER).apply_damage(70, 0, (0, 0))
    env.player(OPPONENT).apply_damage(140, 0, (0, 0))
    assert damage_interaction_reward(env, mode) == pytest.approx(expected)


def test_danger_zone_penalises_height_per_second(env: WarehouseBrawl) -> None:
    player = env.player(PLAYER)
    player.body.position = (0, 5.0)
    assert danger_zone_reward(env, zone_penalty=2) == pytest.approx(-2 * env.dt)
    player.body.position = (0, 1.0)
    assert danger_zone_reward(env, zone_penalty=2) == 0.0


def test_in_state_reward_pays_one_second_per_second_inside_the_state_only(env: WarehouseBrawl) -> None:
    assert in_state_reward(env, AttackState) == 0.0

    env.step({0: env.act_helper.press_keys(["j"]), 1: env.act_helper.zeros()})

    assert isinstance(env.player(PLAYER).state, AttackState)
    assert in_state_reward(env, AttackState) == pytest.approx(env.dt)


def test_holding_too_many_keys(env: WarehouseBrawl) -> None:
    player = env.player(PLAYER)
    player.apply_action(np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0]))
    assert holding_too_many_keys_reward(env) == 0
    player.apply_action(np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0]))
    assert holding_too_many_keys_reward(env) == env.dt


@pytest.mark.parametrize(
    ("reward", "to_player"),
    [(on_win_reward, 1.0), (on_knockout_reward, -1.0), (on_combo_reward, -1.0)],
)
def test_signal_rewards_are_signed_by_who_the_event_happened_to(
    env: WarehouseBrawl, reward: object, to_player: float
) -> None:
    assert (reward(env, PLAYER), reward(env, OPPONENT)) == (to_player, -to_player)  # type: ignore[operator]


@pytest.mark.parametrize(
    ("weapon", "expected"), [(WeaponType.HAMMER, 2.0), (WeaponType.SPEAR, 1.0), (WeaponType.PUNCH, 0.0)]
)
def test_equip_reward_by_weapon(env: WarehouseBrawl, weapon: WeaponType, expected: float) -> None:
    env.player(PLAYER).equip(weapon)
    assert on_equip_reward(env, PLAYER) == expected
    assert on_equip_reward(env, OPPONENT) == 0.0


def test_dropping_to_fists_is_penalised(env: WarehouseBrawl) -> None:
    env.player(PLAYER).equip(WeaponType.PUNCH)
    assert on_drop_reward(env, PLAYER) == -1.0
    env.player(PLAYER).equip(WeaponType.SPEAR)
    assert on_drop_reward(env, PLAYER) == 0.0
