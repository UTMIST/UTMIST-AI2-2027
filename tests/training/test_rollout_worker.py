import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.vec_env import DummyVecEnv

from ai2.training.rollout_worker import PolicyBlueprint, RolloutEnv, Trajectory, policy_weights
from ai2.training.rollouts import fill_buffer
from tests.training.toy_env import ScriptedEpisodes

WIDE_EXPLORATION = {"policy_kwargs": {"log_std_init": 1.0}}
ROLLOUT = 19  # ends on the dones of frames 18 (truncated), 37 and 56


def make_model(rollout: int = ROLLOUT) -> PPO:
    torch.manual_seed(0)
    return PPO(
        "MlpPolicy",
        DummyVecEnv([ScriptedEpisodes]),
        n_steps=rollout,
        batch_size=rollout,
        device="cpu",
        **WIDE_EXPLORATION,
    )


def collector_for(model: PPO) -> RolloutEnv:
    env = RolloutEnv(ScriptedEpisodes())
    env.load_policy(PolicyBlueprint.of(model))
    return env


def collect(model: PPO, env: RolloutEnv, rollout: int = ROLLOUT) -> Trajectory:
    torch.manual_seed(1)
    return env.collect_rollout(policy_weights(model.policy), rollout)


def test_stored_values_and_log_probs_come_from_the_policy_that_acted() -> None:
    model = make_model()
    env = collector_for(model)

    trajectory = collect(model, env)

    with torch.no_grad():
        values, log_probs, _ = model.policy.evaluate_actions(
            torch.as_tensor(trajectory.observations), torch.as_tensor(trajectory.actions)
        )
    np.testing.assert_allclose(trajectory.values, values.numpy().ravel(), atol=1e-5)
    np.testing.assert_allclose(trajectory.log_probs, log_probs.numpy(), atol=1e-5)


def test_the_env_gets_clipped_actions_while_the_buffer_keeps_the_sample() -> None:
    model = make_model()
    env = collector_for(model)

    trajectory = collect(model, env)

    sent = np.stack(env.get_wrapper_attr("received"))
    assert np.abs(trajectory.actions).max() > 1
    np.testing.assert_array_equal(sent, np.clip(trajectory.actions, -1, 1))


def test_episode_starts_follow_the_episode_ends_and_continue_across_rollouts() -> None:
    model = make_model()
    env = collector_for(model)

    first = collect(model, env)
    second = collect(model, env)

    # episodes last 4, 7, 3, 5, 4 ... steps: ends after frames 3, 10, 13, 18, 22 (zero-based)
    ends = {3, 10, 13, 18, 22, 29, 32, 37}
    frames = np.arange(2 * ROLLOUT)
    expected = np.array([frame == 0 or frame - 1 in ends for frame in frames])
    np.testing.assert_array_equal(np.concatenate([first.episode_starts, second.episode_starts]), expected)
    assert [e.length for e in first.episodes] == [4, 7, 3, 5]


def test_only_a_truncated_episode_bootstraps_from_the_value_of_its_last_observation() -> None:
    model = make_model()
    env = collector_for(model)

    trajectory = collect(model, env)

    base = 1.0 + np.clip(trajectory.actions[:, 0], -1, 1)
    bootstrap = trajectory.rewards - base
    for frame, terminal_obs in env.get_wrapper_attr("terminal_observations").items():
        if frame >= ROLLOUT:
            continue
        with torch.no_grad():
            value = model.policy.predict_values(model.policy.obs_to_tensor(terminal_obs)[0]).item()
        truncated = frame in (10, 18)
        np.testing.assert_allclose(bootstrap[frame], model.gamma * value if truncated else 0.0, atol=1e-5)
    assert np.count_nonzero(np.abs(bootstrap) > 1e-6) == 2


@pytest.mark.parametrize("rollout", [ROLLOUT, 17], ids=["ending_on_dones", "ending_mid_episode"])
def test_returns_and_advantages_match_sb3s_own_collection_across_rollout_boundaries(rollout: int) -> None:
    reference = make_model(rollout)
    reference_env = reference.get_env()
    assert reference_env is not None
    _, callback = reference._setup_learn(10 * rollout, None, reset_num_timesteps=False)
    mine = make_model(rollout)
    env = collector_for(mine)
    buffer = RolloutBuffer(
        rollout, mine.observation_space, mine.action_space, "cpu", mine.gae_lambda, mine.gamma
    )

    for _ in range(3):
        torch.manual_seed(1)
        reference.collect_rollouts(reference_env, callback, reference.rollout_buffer, rollout)
        fill_buffer(buffer, [collect(mine, env, rollout)])

        expected = reference.rollout_buffer
        for name in ("observations", "actions", "rewards", "episode_starts", "values", "log_probs"):
            np.testing.assert_allclose(
                getattr(buffer, name), getattr(expected, name), atol=1e-5, err_msg=name
            )
        np.testing.assert_allclose(buffer.advantages, expected.advantages, atol=1e-5, err_msg="advantages")
        np.testing.assert_allclose(buffer.returns, expected.returns, atol=1e-5, err_msg="returns")
