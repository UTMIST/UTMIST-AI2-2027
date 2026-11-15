"""Deterministic closed-loop policy used to record the golden trajectories."""

import numpy as np

from ai2.game.core.keys import Key

W, A, S, D, SPACE, H, L, J, K, G = (key.action_index for key in Key)
KEY_PROBS = np.array([0.15, 0.35, 0.15, 0.35, 0.25, 0.3, 0.15, 0.3, 0.25, 0.03])
OPPONENT_OFFSET = 32


class ScriptedFighter:
    """Mixes chasing the opponent, recovering to the stage and random key mashing."""

    def __init__(self, rng: np.random.RandomState):
        self.rng = rng
        self.mode = "chase"
        self.mode_left = 0
        self.held = np.zeros(len(Key))
        self.hold_left = 0

    def act(self, obs: np.ndarray, t: int) -> np.ndarray:
        rng = self.rng
        if self.mode_left <= 0:
            self.mode = rng.choice(["chase", "random", "idle"], p=[0.65, 0.3, 0.05])
            self.mode_left = rng.randint(15, 70)
        self.mode_left -= 1
        x, y, ox, oy = obs[0], obs[1], obs[OPPONENT_OFFSET], obs[OPPONENT_OFFSET + 1]
        action = np.zeros(len(Key))
        if abs(x) > 9.0 or y > 4.0:
            action[A if x > 0 else D] = 1
            action[SPACE] = t % 2
            if rng.rand() < 0.2:
                action[[W, K]] = 1
            return action
        if self.mode == "idle":
            return action
        if self.mode == "random":
            if self.hold_left <= 0:
                self.held = (rng.rand(len(Key)) < KEY_PROBS).astype(float)
                self.hold_left = rng.randint(1, 14)
            self.hold_left -= 1
            return self.held.copy()
        action[D if ox > x else A] = 1
        if oy < y - 0.5 and rng.rand() < 0.3:
            action[SPACE] = 1
        if abs(ox - x) < 2.5 and abs(oy - y) < 2.0:
            r = rng.rand()
            if r < 0.45:
                action[J] = 1
            elif r < 0.8:
                action[K] = 1
            action[rng.choice([W, S, A, D])] = rng.rand() < 0.5
        if rng.rand() < 0.04:
            action[L] = 1
        if rng.rand() < 0.1:
            action[H] = 1
        if rng.rand() < 0.01:
            action[G] = 1
        return action
