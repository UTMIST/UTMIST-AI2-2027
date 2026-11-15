"""Example reward and signal-reward functions to combine into a `RewardManager`.

Per-step functions take the environment and return a float. Signal functions additionally
receive `agent` (an `AgentLabel`: who the event happened to); the first argument is the
environment in both cases.
"""

from enum import Enum

import numpy as np

from ai2.game import (
    PRESS_THRESHOLD,
    AgentLabel,
    BackDashState,
    PlayerObjectState,
    WarehouseBrawl,
    WeaponType,
)

DAMAGE_REWARD_SCALE = 140
MAX_HELD_KEYS = 3
HAMMER_EQUIP_REWARD = 2.0
SPEAR_EQUIP_REWARD = 1.0
PUNCH_DROP_REWARD = -1.0


class RewardMode(Enum):
    """Whose damage `damage_interaction_reward` counts."""

    ASYMMETRIC_OFFENSIVE = 0
    """Damage the player dealt."""
    SYMMETRIC = 1
    """Damage dealt minus damage taken."""
    ASYMMETRIC_DEFENSIVE = 2
    """Minus the damage the player took."""


def base_height_l2(env: WarehouseBrawl, target_height: float, label: AgentLabel = AgentLabel.PLAYER) -> float:
    """Squared distance of a player's height from `target_height`."""
    return (env.player(label).body.position.y - target_height) ** 2


def damage_interaction_reward(env: WarehouseBrawl, mode: RewardMode = RewardMode.SYMMETRIC) -> float:
    """Damage dealt and/or avoided this frame, depending on `mode`, scaled by 1/140."""
    damage_taken = env.player(AgentLabel.PLAYER).damage_taken_this_frame
    damage_dealt = env.player(AgentLabel.OPPONENT).damage_taken_this_frame

    match mode:
        case RewardMode.ASYMMETRIC_OFFENSIVE:
            reward = damage_dealt
        case RewardMode.SYMMETRIC:
            reward = damage_dealt - damage_taken
        case RewardMode.ASYMMETRIC_DEFENSIVE:
            reward = -damage_taken
    return reward / DAMAGE_REWARD_SCALE


def danger_zone_reward(env: WarehouseBrawl, zone_penalty: float = 1, zone_height: float = 4.2) -> float:
    """Penalty per second spent at or above `zone_height`."""
    player = env.player(AgentLabel.PLAYER)
    reward = -zone_penalty if player.body.position.y >= zone_height else 0.0
    return reward * env.dt


def in_state_reward(env: WarehouseBrawl, desired_state: type[PlayerObjectState] = BackDashState) -> float:
    """One unit per second spent in `desired_state`."""
    player = env.player(AgentLabel.PLAYER)
    return (1 if isinstance(player.state, desired_state) else 0.0) * env.dt


def head_to_middle_reward(env: WarehouseBrawl) -> float:
    """Horizontal progress this frame toward x = 0."""
    player = env.player(AgentLabel.PLAYER)
    multiplier = -1 if player.body.position.x > 0 else 1
    return multiplier * (player.body.position.x - player.prev_x)


def head_to_opponent_reward(env: WarehouseBrawl) -> float:
    """Horizontal progress this frame toward the opponent."""
    player = env.player(AgentLabel.PLAYER)
    opponent = env.player(AgentLabel.OPPONENT)
    multiplier = -1 if player.body.position.x > opponent.body.position.x else 1
    return multiplier * (player.body.position.x - player.prev_x)


def holding_too_many_keys_reward(env: WarehouseBrawl) -> float:
    """One frame's duration when more than three keys are held (use with a negative weight)."""
    player = env.player(AgentLabel.PLAYER)
    return env.dt if (np.array(player.cur_action) > PRESS_THRESHOLD).sum() > MAX_HELD_KEYS else 0


def on_win_reward(_env: WarehouseBrawl, agent: AgentLabel) -> float:
    return 1.0 if agent == AgentLabel.PLAYER else -1.0


def on_knockout_reward(_env: WarehouseBrawl, agent: AgentLabel) -> float:
    return -1.0 if agent == AgentLabel.PLAYER else 1.0


on_combo_reward = on_knockout_reward


def on_equip_reward(env: WarehouseBrawl, agent: AgentLabel) -> float:
    if agent == AgentLabel.PLAYER:
        weapon = env.player(AgentLabel.PLAYER).weapon
        if weapon == WeaponType.HAMMER:
            return HAMMER_EQUIP_REWARD
        if weapon == WeaponType.SPEAR:
            return SPEAR_EQUIP_REWARD
    return 0.0


def on_drop_reward(env: WarehouseBrawl, agent: AgentLabel) -> float:
    if agent == AgentLabel.PLAYER and env.player(AgentLabel.PLAYER).weapon == WeaponType.PUNCH:
        return PUNCH_DROP_REWARD
    return 0.0
