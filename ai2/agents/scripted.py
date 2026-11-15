"""Hand-written agents: no learning, no checkpoints."""

from collections.abc import Sequence

import numpy as np
import pygame

from ai2.agents.base import Agent
from ai2.game import Key, KOState, StunState

ActionSheet = Sequence[tuple[int, Sequence[Key]]]

# (frames to hold, keys held) pairs, played in order and then held on the last entry.
DEFAULT_ACTION_SHEET: ActionSheet = (
    (10, [Key.A]),
    (1, [Key.L]),
    (20, [Key.A]),
    (3, [Key.A, Key.J]),
    (30, []),
    (7, [Key.D]),
    (1, [Key.A]),
    (4, [Key.A, Key.L]),
    (1, [Key.A]),
    (4, [Key.A, Key.L]),
    (1, [Key.A]),
    (4, [Key.A, Key.L]),
    (1, [Key.A]),
    (4, [Key.A, Key.L]),
    (20, []),
    *((15, [Key.SPACE]), (5, [])) * 5,
)

KEYBOARD_BINDINGS = {
    pygame.K_w: Key.W,
    pygame.K_a: Key.A,
    pygame.K_s: Key.S,
    pygame.K_d: Key.D,
    pygame.K_SPACE: Key.SPACE,
    pygame.K_h: Key.H,
    pygame.K_j: Key.J,
    pygame.K_k: Key.K,
    pygame.K_l: Key.L,
    pygame.K_g: Key.G,
}

KNOCKED_OUT_STATES = (StunState.observation_index, KOState.observation_index)
ARENA_HALF_WIDTH = 10.67 / 2
JUMP_HEIGHT_THRESHOLD = 1.6
ATTACK_RANGE_SQUARED = 4.0


class ConstantAgent(Agent):
    """Stands idle (all-zero action). Not a useful training opponent."""

    def predict(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        return self.act_helper.zeros()


class RandomAgent(Agent):
    """Samples uniformly from the action space."""

    def predict(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        return np.asarray(self.action_space.sample())


class BasedAgent(Agent):
    """Walks toward the opponent, jumps and attacks when close, and recovers when off the stage."""

    def __init__(self) -> None:
        super().__init__()
        self._time = 0

    def predict(self, obs: np.ndarray) -> np.ndarray:
        self._time += 1
        pos = self.obs_helper.get_section(obs, "player_pos")
        opp_pos = self.obs_helper.get_section(obs, "opponent_pos")
        opp_knocked_out = int(self.obs_helper.get_section(obs, "opponent_state")[0]) in KNOCKED_OUT_STATES
        action = self.act_helper.zeros()

        if pos[0] > ARENA_HALF_WIDTH:
            action = self.act_helper.press_keys([Key.A])
        elif pos[0] < -ARENA_HALF_WIDTH:
            action = self.act_helper.press_keys([Key.D])
        elif not opp_knocked_out:
            action = self.act_helper.press_keys([Key.D] if opp_pos[0] > pos[0] else [Key.A])

        if (pos[1] > JUMP_HEIGHT_THRESHOLD or pos[1] > opp_pos[1]) and self._time % 2 == 0:
            action = self.act_helper.press_keys([Key.SPACE], action)

        if (pos[0] - opp_pos[0]) ** 2 + (pos[1] - opp_pos[1]) ** 2 < ATTACK_RANGE_SQUARED:
            action = self.act_helper.press_keys([Key.J], action)
        return action


class ClockworkAgent(Agent):
    """Replays a sheet of (duration, keys) steps, then keeps holding the last one."""

    def __init__(self, action_sheet: ActionSheet | None = None) -> None:
        super().__init__()
        self._action_sheet = DEFAULT_ACTION_SHEET if action_sheet is None else action_sheet
        self._steps = 0
        self._action_index = 0
        self._current_action_end = 0
        self._current_keys: Sequence[Key] = ()

    def predict(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        if self._steps >= self._current_action_end and self._action_index < len(self._action_sheet):
            hold_time, self._current_keys = self._action_sheet[self._action_index]
            self._current_action_end = self._steps + hold_time
            self._action_index += 1
        self._steps += 1
        return self.act_helper.press_keys(self._current_keys)


class UserInputAgent(Agent):
    """Plays from the keyboard: WASD, space, and H/J/K/L/G."""

    def predict(self, obs: np.ndarray) -> np.ndarray:  # noqa: ARG002
        pressed = pygame.key.get_pressed()
        action = self.act_helper.zeros()
        for key_code, name in KEYBOARD_BINDINGS.items():
            if pressed[key_code]:
                action = self.act_helper.press_keys([name], action)
        return action
