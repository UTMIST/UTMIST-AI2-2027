from pathlib import Path

import gymnasium
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from ai2.training import CheckpointDirectory, CheckpointMode, SaveHandler

TINY_PPO = {"n_steps": 64, "batch_size": 32, "n_epochs": 1}


def directory(tmp_path: Path, **kwargs: object) -> CheckpointDirectory:
    return CheckpointDirectory(tmp_path, "run", **kwargs)  # type: ignore[arg-type]


def learn(model_steps: int, save_handler: SaveHandler) -> PPO:
    model = PPO("MlpPolicy", gymnasium.make("CartPole-v1"), **TINY_PPO)
    model.learn(model_steps, callback=save_handler)
    return model


def names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def touch_checkpoints(folder: Path, steps: list[int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for step in steps:
        (folder / f"rl_model_{step}_steps.zip").write_text("x")


@pytest.mark.parametrize("max_saved", [0, -1])
def test_max_saved_must_keep_at_least_one_checkpoint(tmp_path: Path, max_saved: int) -> None:
    with pytest.raises(ValueError, match="max_saved"):
        directory(tmp_path, max_saved=max_saved)


def test_force_mode_clears_the_existing_run(tmp_path: Path) -> None:
    touch_checkpoints(tmp_path / "run", [100])
    checkpoints = directory(tmp_path, mode=CheckpointMode.FORCE)
    assert names(tmp_path / "run") == []
    assert checkpoints.checkpoints() == []


def test_checkpoints_are_saved_every_save_freq_steps_and_at_the_end_then_rotated(tmp_path: Path) -> None:
    checkpoints = directory(tmp_path, max_saved=2)

    learn(300, SaveHandler(checkpoints, save_freq=100))  # PPO rounds up to whole rollouts: 320 steps

    assert names(tmp_path / "run") == ["rl_model_300_steps.zip", "rl_model_320_steps.zip"]
    assert [path.name for path in checkpoints.checkpoints()] == names(tmp_path / "run")


def test_max_saved_none_keeps_everything(tmp_path: Path) -> None:
    learn(192, SaveHandler(directory(tmp_path, max_saved=None), save_freq=64))
    assert names(tmp_path / "run") == [f"rl_model_{steps}_steps.zip" for steps in (128, 192, 64)]


def test_save_freq_not_divisible_by_num_envs_still_saves(tmp_path: Path) -> None:
    checkpoints = directory(tmp_path, max_saved=None)
    model = PPO("MlpPolicy", make_vec_env("CartPole-v1", n_envs=3), n_steps=8, batch_size=24, n_epochs=1)

    model.learn(48, callback=SaveHandler(checkpoints, save_freq=10))

    # the count moves 3 at a time and never lands on 10 or 20: each period of 10 is saved once, when entered;
    # the last file is the end-of-training save
    assert names(tmp_path / "run") == [f"rl_model_{steps}_steps.zip" for steps in (12, 21, 30, 42, 48)]


def test_a_resumed_run_does_not_save_until_a_new_period_starts(tmp_path: Path) -> None:
    checkpoints = directory(tmp_path, max_saved=None)
    model = PPO("MlpPolicy", gymnasium.make("CartPole-v1"), **TINY_PPO)
    model.learn(64, callback=SaveHandler(checkpoints, save_freq=64))
    assert names(tmp_path / "run") == ["rl_model_64_steps.zip"]

    model.learn(32, callback=SaveHandler(checkpoints, save_freq=1000), reset_num_timesteps=False)

    assert names(tmp_path / "run") == ["rl_model_128_steps.zip", "rl_model_64_steps.zip"]


def test_resume_orders_checkpoints_numerically_and_trims_to_max_saved(tmp_path: Path) -> None:
    touch_checkpoints(tmp_path / "run", [900, 20000, 1200, 100])
    (tmp_path / "run" / "notes.txt").write_text("ignored")

    checkpoints = directory(tmp_path, mode=CheckpointMode.RESUME, max_saved=3)

    assert [path.name for path in checkpoints.checkpoints()] == [
        "rl_model_900_steps.zip",
        "rl_model_1200_steps.zip",
        "rl_model_20000_steps.zip",
    ]
    assert checkpoints.latest() == tmp_path / "run" / "rl_model_20000_steps.zip"
    assert checkpoints.random() in checkpoints.checkpoints()


def test_the_directory_reflects_files_written_after_it_was_created(tmp_path: Path) -> None:
    checkpoints = directory(tmp_path, mode=CheckpointMode.RESUME)
    assert checkpoints.latest() is None

    touch_checkpoints(tmp_path / "run", [64, 128])

    assert checkpoints.latest() == tmp_path / "run" / "rl_model_128_steps.zip"


def test_a_run_folder_removed_while_listing_has_no_checkpoints(tmp_path: Path) -> None:
    checkpoints = directory(tmp_path, mode=CheckpointMode.FORCE)
    (tmp_path / "run").rmdir()
    assert checkpoints.checkpoints() == [] and checkpoints.latest() is None and checkpoints.random() is None


def test_resuming_a_missing_or_empty_run_has_no_checkpoints(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    for run in ("empty", "never_started"):
        fresh = CheckpointDirectory(tmp_path, run, mode=CheckpointMode.RESUME)
        assert fresh.checkpoints() == [] and fresh.latest() is None and fresh.random() is None


def test_saving_leaves_no_partial_file_behind(tmp_path: Path) -> None:
    checkpoints = directory(tmp_path)
    model = PPO("MlpPolicy", gymnasium.make("CartPole-v1"), **TINY_PPO)

    saved = checkpoints.save(model)

    assert names(tmp_path / "run") == [saved.name]
    assert PPO.load(saved).num_timesteps == 0


def test_save_freq_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="save_freq"):
        SaveHandler(directory(tmp_path), save_freq=0)
