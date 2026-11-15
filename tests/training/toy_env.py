"""A deterministic env whose episodes end on a schedule, for checking what rollouts store."""

from typing import Any

import gymnasium
import numpy as np

SCHEDULE = ((4, "terminated"), (7, "truncated"), (3, "terminated"), (5, "truncated"))


class ScriptedEpisodes(gymnasium.Env[np.ndarray, np.ndarray]):
    """Episode k lasts `SCHEDULE[k % 4][0]` steps and then terminates or hits its time limit.

    The reward is 1 plus the action it receives, so rewards reveal which action reached the env.
    """

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (3,), np.float32)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.received: list[np.ndarray] = []
        self.terminal_observations: dict[int, np.ndarray] = {}
        self._episode = -1
        self._time = 0
        self._frame = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._episode += 1
        self._time = 0
        return self._observation(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.received.append(np.array(action))
        self._time += 1
        length, ending = SCHEDULE[self._episode % len(SCHEDULE)]
        over = self._time == length
        observation = self._observation()
        if over:
            self.terminal_observations[self._frame] = observation
        self._frame += 1
        return (
            observation,
            1.0 + float(action[0]),
            over and ending == "terminated",
            over and ending == "truncated",
            {},
        )

    def _observation(self) -> np.ndarray:
        return np.array([self._episode, self._time, self._time % 2], dtype=np.float32)
