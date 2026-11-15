"""The reward configuration the golden rewards were recorded with; unlike `user/`, it never changes."""

from ai2.game import AttackState, SignalName
from ai2.training import (
    RewardManager,
    RewardTerm,
    SignalSubscription,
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


def recorded_reward_manager() -> RewardManager:
    return RewardManager(
        {
            "danger_zone_reward": RewardTerm(func=danger_zone_reward, weight=0.5),
            "damage_interaction_reward": RewardTerm(func=damage_interaction_reward, weight=1.0),
            "penalize_attack_reward": RewardTerm(
                func=in_state_reward, weight=-0.04, params={"desired_state": AttackState}
            ),
            "holding_too_many_keys_reward": RewardTerm(func=holding_too_many_keys_reward, weight=-0.01),
        },
        {
            "on_win_reward": SignalSubscription(SignalName.WIN, RewardTerm(on_win_reward, weight=50)),
            "on_knockout_reward": SignalSubscription(
                SignalName.KNOCKOUT, RewardTerm(on_knockout_reward, weight=8)
            ),
            "on_combo_reward": SignalSubscription(
                SignalName.HIT_DURING_STUN, RewardTerm(on_combo_reward, weight=5)
            ),
            "on_equip_reward": SignalSubscription(
                SignalName.WEAPON_EQUIP, RewardTerm(on_equip_reward, weight=10)
            ),
            "on_drop_reward": SignalSubscription(
                SignalName.WEAPON_DROP, RewardTerm(on_drop_reward, weight=15)
            ),
        },
    )
