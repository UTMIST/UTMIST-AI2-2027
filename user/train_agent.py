"""Train your agent with self-play: `uv run python -m user.train_agent`.

It trains `SubmittedAgent` from `user/my_agent.py`, the class you submit, and continues from the
latest checkpoint of the run if there is one. Edit `gen_reward_manager` to shape the reward and the
`__main__` block to pick the opponents and save settings.

Speed: `NUM_ENVS` copies of the game run in their own processes to collect experience, each playing
with its own copy of the model. `n_steps` in the model settings is the rollout of one update across all
copies, so changing `NUM_ENVS` changes speed, not the size of an update. `DEVICE` is where the model runs.
"""

import logging
import os

from ai2.agents import BasedAgent, ConstantAgent
from ai2.game import AttackState, CameraResolution, SignalName
from ai2.training import (
    AgentOpponent,
    CheckpointDirectory,
    CheckpointMode,
    OpponentsCfg,
    RewardManager,
    RewardTerm,
    SelfPlayRandom,
    SignalSubscription,
    TrainLogging,
    WeightedOpponent,
    damage_interaction_reward,
    danger_zone_reward,
    holding_too_many_keys_reward,
    in_state_reward,
    on_combo_reward,
    on_drop_reward,
    on_equip_reward,
    on_knockout_reward,
    on_win_reward,
    train,
)
from user.my_agent import SubmittedAgent

NUM_ENVS = max(
    1, (os.cpu_count() or 1) - 1
)  # one core is left for the learner; 1 runs without extra processes
# This small network trains faster on the CPU (about 8x on an Apple M-series chip, where MPS is slower than
# CPU for inference and for updates). None picks CUDA, else MPS, else CPU: try it with a much bigger network.
DEVICE = "cpu"


def gen_reward_manager() -> RewardManager:
    """Per-step reward terms plus one-off rewards fired by game signals (weights are yours to tune)."""
    reward_functions = {
        "danger_zone_reward": RewardTerm(func=danger_zone_reward, weight=0.5),
        "damage_interaction_reward": RewardTerm(func=damage_interaction_reward, weight=1.0),
        "penalize_attack_reward": RewardTerm(
            func=in_state_reward, weight=-0.04, params={"desired_state": AttackState}
        ),
        "holding_too_many_keys_reward": RewardTerm(func=holding_too_many_keys_reward, weight=-0.01),
    }
    signal_subscriptions = {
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
        "on_drop_reward": SignalSubscription(SignalName.WEAPON_DROP, RewardTerm(on_drop_reward, weight=15)),
    }
    return RewardManager(reward_functions, signal_subscriptions)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    checkpoints = CheckpointDirectory(
        save_path="checkpoints",
        run_name="experiment_9",
        max_saved=40,
        mode=CheckpointMode.RESUME,  # RESUME keeps the run's checkpoints; FORCE deletes the run folder first
    )
    latest = checkpoints.latest()
    my_agent = SubmittedAgent(file_path=latest) if latest else SubmittedAgent(fresh=True)

    opponent_cfg = OpponentsCfg(
        {
            "self_play": WeightedOpponent(8, SelfPlayRandom(SubmittedAgent, checkpoints)),
            "constant_agent": WeightedOpponent(0.5, AgentOpponent(ConstantAgent)),
            "based_agent": WeightedOpponent(1.5, AgentOpponent(BasedAgent)),
        }
    )

    train(
        my_agent,
        gen_reward_manager,
        checkpoints,
        opponent_cfg,
        CameraResolution.LOW,
        num_envs=NUM_ENVS,
        device=DEVICE,
        save_freq=100_000,
        train_timesteps=1_000_000_000,
        train_logging=TrainLogging.PLOT,
    )
