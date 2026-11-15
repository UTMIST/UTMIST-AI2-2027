from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pymunk

from ai2.game.actions import build_act_helper
from ai2.game.arena import ArenaSignals, build_arena
from ai2.game.combat.attack_library import load_attack_tables
from ai2.game.constants import FPS
from ai2.game.core.enums import AgentLabel, CameraResolution, SignalName
from ai2.game.core.signal import Signal
from ai2.game.core.stats import PlayerStats
from ai2.game.observation import ObservationContext, build_obs_helper, player_obs
from ai2.game.player.tuning import PlayerTuning
from ai2.game.rendering.camera import Camera

if TYPE_CHECKING:
    import gymnasium

    from ai2.game.core.spaces import ActHelper, ObsHelper
    from ai2.game.player.player import Player
    from ai2.game.weapons.controller import WeaponSpawnController
    from ai2.game.world.moving_platform import MovingPlatform
    from ai2.game.world.scene import Scene

MATCH_SECONDS = 300
GRAVITY = (0, 17.808)


class WarehouseBrawl:
    """Two-player platform fighter; every agent shares the same observation and action spaces."""

    _scene: Scene
    _players: tuple[Player, Player]
    _moving_platform: MovingPlatform
    _weapon_controller: WeaponSpawnController
    _rewards: dict[int, float]
    _terminated: bool
    _cur_action: dict[int, np.ndarray] | None
    _logger: list[dict[str, object]]
    _steps: int

    def __init__(
        self,
        resolution: CameraResolution = CameraResolution.LOW,
        max_timesteps: int = FPS * MATCH_SECONDS,
        agent_names: tuple[str, str] = ("Team 1", "Team 2"),
    ) -> None:
        self._resolution = resolution
        self._agents = (0, 1)
        self._cur_action = None
        self._logger = [{}, {}]
        self._max_timesteps = max_timesteps
        self._agent_names = agent_names

        self._signals = {name: Signal(self) for name in SignalName}
        self._arena_signals = ArenaSignals(
            knockout=self._signals[SignalName.KNOCKOUT],
            hit_during_stun=self._signals[SignalName.HIT_DURING_STUN],
            weapon_drop=self._signals[SignalName.WEAPON_DROP],
            weapon_equip=self._signals[SignalName.WEAPON_EQUIP],
        )

        self._obs_helper = build_obs_helper()
        self._observation_space = self._obs_helper.get_as_box()
        self._act_helper = build_act_helper()
        self._action_space = self._act_helper.get_as_box()

        self._camera = Camera()

        self._tuning = PlayerTuning.for_fps(FPS)
        self._move_tables = load_attack_tables()

        self.reset()

    @property
    def observation_space(self) -> gymnasium.spaces.Box:
        return self._observation_space

    @property
    def action_space(self) -> gymnasium.spaces.Box:
        return self._action_space

    @property
    def obs_helper(self) -> ObsHelper:
        return self._obs_helper

    @property
    def act_helper(self) -> ActHelper:
        return self._act_helper

    @property
    def fps(self) -> int:
        return FPS

    @property
    def dt(self) -> float:
        return 1 / FPS

    @property
    def max_timesteps(self) -> int:
        return self._max_timesteps

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def players(self) -> tuple[Player, Player]:
        return self._players

    @property
    def moving_platform(self) -> MovingPlatform:
        return self._moving_platform

    @property
    def weapon_controller(self) -> WeaponSpawnController:
        return self._weapon_controller

    @property
    def logger(self) -> list[dict[str, object]]:
        """Per-player debug entries of the current frame, shown in the video overlay."""
        return self._logger

    # What `Camera` reads to draw a frame (the `CameraEnv` protocol).
    @property
    def resolution(self) -> CameraResolution:
        return self._resolution

    @property
    def scene(self) -> Scene:
        return self._scene

    @property
    def agent_1_name(self) -> str:
        return self._agent_names[0]

    @property
    def agent_2_name(self) -> str:
        return self._agent_names[1]

    @property
    def cur_action(self) -> dict[int, np.ndarray] | None:
        """The last step's actions; None until the first step."""
        return self._cur_action

    def signal(self, name: SignalName) -> Signal[WarehouseBrawl]:
        return self._signals[name]

    def player(self, label: AgentLabel) -> Player:
        return self._players[0 if label is AgentLabel.PLAYER else 1]

    def show_rewards(self, agent_id: int, step_reward: float, total_reward: float) -> None:
        """Set the reward text the video overlay shows for `agent_id` on the current frame."""
        log = self._logger[agent_id]
        log["reward"] = f"{step_reward:.3f}"
        log["total_reward"] = f"{total_reward:.3f}"

    def get_stats(self, agent_id: int) -> PlayerStats:
        player = self._players[agent_id]
        return PlayerStats(
            damage_taken=player.damage_taken_total, damage_done=player.damage_done, lives_left=player.stocks
        )

    def step(
        self, action: dict[int, np.ndarray]
    ) -> tuple[dict[int, np.ndarray], dict[int, float], bool, bool, dict[str, Any]]:
        self._cur_action = action
        self._rewards = dict.fromkeys(self._agents, 0)
        self._terminated = False

        for player in self._players:
            player.start_frame()
        for agent in self._agents:
            self._apply_action(agent, action[agent])

        self._scene.physics_process()
        self._logger = [player.debug_entry() for player in self._players]

        self._space.step(self.dt)
        self._steps += 1

        self._weapon_controller.process(self._players, self._steps)

        truncated = self._steps >= self._max_timesteps
        return self._observations(), self._rewards, self._terminated, truncated, {}

    def _apply_action(self, agent: int, action: np.ndarray) -> None:
        player = self._players[agent]
        player.apply_action(action)

        x = player.body.position.x
        self._rewards[agent] += (1 if x < 0 else -1) * (x - player.prev_x)

        if player.stocks <= 0:
            self._terminated = True
            self._signals[SignalName.WIN].emit(agent=self._players[1 - agent].agent_label)

    def reset(self) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
        self._space = pymunk.Space()
        self._space.gravity = GRAVITY

        self._steps = 0
        self._rewards = dict.fromkeys(self._agents, 0)

        self._camera.reset(self)

        arena = build_arena(
            self._space, self._tuning, self._move_tables, self._camera.pixels_per_unit, self._arena_signals
        )
        self._scene = arena.scene
        self._players = arena.players
        self._moving_platform = arena.moving_platform
        self._weapon_controller = arena.weapons

        return self._observations(), {}

    def observe(self, agent: int) -> np.ndarray:
        return self._observations()[agent]

    def _observations(self) -> dict[int, np.ndarray]:
        """Each agent sees itself, then its opponent; a player is read once for both views."""
        context = ObservationContext(self._weapon_controller.spawners, self._moving_platform)
        values = [player_obs(player, context) for player in self._players]
        return {agent: np.array(values[agent] + values[1 - agent]) for agent in self._agents}

    def render(self) -> np.ndarray:
        """The current frame as an RGB array of shape (width, height, 3)."""
        return self._camera.get_frame(self)

    def close(self) -> None:
        self._camera.close()
