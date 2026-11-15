"""Re-record the golden fixtures: `uv run python -m tests.golden.record`.

Run this only when game mechanics are changed on purpose; it overwrites the expected
trajectories with whatever the current engine produces.
"""

import os
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from ai2.agents import BasedAgent, ClockworkAgent
from ai2.game import MatchStats
from ai2.match import run_match
from tests.golden.harness import instrumented_env
from tests.golden.scripted_fighter import ScriptedFighter
from tests.golden.test_trajectories import FIXTURES, SEEDS
from user.train_agent import gen_reward_manager

MAX_STEPS = 3000
MATCH_SEED = 7
MATCH_TIMESTEPS = 900


def record_trajectory(seed: int) -> dict[str, np.ndarray]:
    env, events = instrumented_env(seed)
    rng = np.random.RandomState(seed)
    fighters = [ScriptedFighter(rng), ScriptedFighter(rng)]
    reward_manager = gen_reward_manager()
    reward_manager.subscribe_signals(env)
    observations, _ = env.reset()
    actions, obs, env_rewards, manager_rewards, terminated = [], [], [], [], []
    for t in range(MAX_STEPS):
        actions.append([fighters[0].act(observations[0], t), fighters[1].act(observations[1], t)])
        observations, rewards, done, _, _ = env.step({0: actions[-1][0], 1: actions[-1][1]})
        obs.append(np.stack([observations[0], observations[1]]).astype(np.float64))
        env_rewards.append([rewards[0], rewards[1]])
        manager_rewards.append(reward_manager.process(env))
        terminated.append(done)
        if done:
            break
    env.close()
    return {
        "actions": np.array(actions),
        "obs": np.array(obs),
        "env_rewards": np.array(env_rewards),
        "manager_rewards": np.array(manager_rewards),
        "terminated": np.array(terminated),
        "events": np.array(events, dtype=np.int64).reshape(-1, 3),
    }


def match_stats_vector(stats: MatchStats) -> np.ndarray:
    players = (stats.player1, stats.player2)
    per_player = [value for p in players for value in (p.damage_taken, p.damage_done, p.lives_left)]
    return np.array([stats.match_time, *per_player, stats.player1_result.value])


def main() -> None:
    for seed in SEEDS:
        np.savez_compressed(FIXTURES / f"trajectory_seed{seed}.npz", **record_trajectory(seed))
    random.seed(MATCH_SEED)
    stats = run_match(BasedAgent(), ClockworkAgent(), max_timesteps=MATCH_TIMESTEPS)
    np.save(FIXTURES / f"match_stats_seed{MATCH_SEED}.npy", match_stats_vector(stats))


if __name__ == "__main__":
    main()
