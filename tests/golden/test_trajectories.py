"""Golden-master regression: the engine must replay recorded matches exactly.

The fixtures were recorded from the original 2025 engine. A failure here means game
mechanics changed. If that is intentional, re-record with `python -m tests.golden.record`.
"""

from pathlib import Path

import numpy as np
import pytest

from ai2.game import RESOLUTION_SIZES, CameraResolution
from tests.golden.harness import instrumented_env

FIXTURES = Path(__file__).parent / "fixtures"
SEEDS = [0, 1, 2, 3, 4, 5]
RENDERED_SEED = 0
RENDERED_STEPS = 120
RENDER_EVERY = 40


def replay(seed: int, actions: np.ndarray, render_every: int = 0) -> dict[str, np.ndarray]:
    env, events = instrumented_env(seed)
    env.reset()
    obs, rewards, terminated, frames = [], [], [], []
    for t, (action_1, action_2) in enumerate(actions):
        step_obs, step_rewards, done, _, _ = env.step({0: action_1, 1: action_2})
        obs.append(np.stack([step_obs[0], step_obs[1]]).astype(np.float64))
        rewards.append([step_rewards[0], step_rewards[1]])
        terminated.append(done)
        if render_every and t % render_every == 0:
            frames.append(np.asarray(env.render()))
    env.close()
    return {
        "obs": np.array(obs),
        "env_rewards": np.array(rewards),
        "terminated": np.array(terminated),
        "events": np.array(events, dtype=np.int64).reshape(-1, 3),
        "frames": frames,
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_engine_replays_recorded_match(seed: int) -> None:
    golden = np.load(FIXTURES / f"trajectory_seed{seed}.npz")
    actual = replay(seed, golden["actions"])

    mismatch = np.argwhere(~np.isclose(actual["obs"], golden["obs"], rtol=0, atol=1e-9))
    assert mismatch.size == 0, f"first divergence at (step, agent, obs index) = {mismatch[0]}"
    np.testing.assert_allclose(actual["env_rewards"], golden["env_rewards"], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(actual["terminated"], golden["terminated"])
    np.testing.assert_array_equal(actual["events"], golden["events"])


@pytest.fixture(scope="module")
def rendered_actions() -> np.ndarray:
    return np.load(FIXTURES / f"trajectory_seed{RENDERED_SEED}.npz")["actions"][:RENDERED_STEPS]


def test_rendered_frames_have_the_resolution_shape_and_are_reproducible(rendered_actions: np.ndarray) -> None:
    height, width = RESOLUTION_SIZES[CameraResolution.LOW]

    first = replay(RENDERED_SEED, rendered_actions, render_every=RENDER_EVERY)["frames"]
    second = replay(RENDERED_SEED, rendered_actions, render_every=RENDER_EVERY)["frames"]

    assert len(first) == RENDERED_STEPS // RENDER_EVERY
    assert all(frame.shape == (width, height, 3) and frame.std() > 0 for frame in first)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    assert not np.array_equal(first[0], first[-1]), "the scene never changes between frames"


def test_rendering_does_not_change_the_simulation(rendered_actions: np.ndarray) -> None:
    without_rendering = replay(RENDERED_SEED, rendered_actions)
    with_rendering = replay(RENDERED_SEED, rendered_actions, render_every=3)

    np.testing.assert_array_equal(with_rendering["obs"], without_rendering["obs"])
    np.testing.assert_array_equal(with_rendering["events"], without_rendering["events"])


def test_a_players_position_is_drawn_on_the_frame() -> None:
    env, _ = instrumented_env(RENDERED_SEED)
    env.reset()
    before = env.render()

    env.players[0].body.position = (-8, -2)
    after = env.render()
    env.close()

    changed = np.argwhere((before != after).any(axis=2))
    assert changed.size > 0
    assert before.shape == after.shape
