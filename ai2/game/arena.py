from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pymunk

from ai2.game.constants import PLAYER
from ai2.game.player.player import Player
from ai2.game.player.world import PlayerWorld
from ai2.game.weapons.controller import WeaponSpawnController
from ai2.game.weapons.pool import WeaponPool
from ai2.game.weapons.spawner import WeaponSpawner, random_spawn_x
from ai2.game.world.ground import Ground
from ai2.game.world.moving_platform import MovingPlatform
from ai2.game.world.scene import Scene

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ai2.game.combat.attack_library import MoveTable
    from ai2.game.core.enums import WeaponType
    from ai2.game.core.signal import AgentSignal
    from ai2.game.player.tuning import PlayerTuning

MOVING_PLATFORM_ID = 1
MOVING_PLATFORM_WAYPOINTS = ((1, 0.0), (-1, 2.0))
START_X = 5
SPAWNER_COOLDOWN_RANGE = (500, 700)
SPAWNER_DESPAWN_FRAMES = 350
# (side of the stage, y) of each weapon spawner
SPAWNER_PLACEMENTS = ((1, 0 + 0.7), (-1, 2 + 0.7))


@dataclass(frozen=True, slots=True)
class ArenaSignals:
    """The events the objects of an arena raise."""

    knockout: AgentSignal
    hit_during_stun: AgentSignal
    weapon_drop: AgentSignal
    weapon_equip: AgentSignal


@dataclass(frozen=True, slots=True)
class Arena:
    """Everything a match is played with: the stage, the two players and the weapon spawners."""

    scene: Scene
    grounds: tuple[Ground, Ground]
    moving_platform: MovingPlatform
    players: tuple[Player, Player]
    weapons: WeaponSpawnController


def build_arena(
    space: pymunk.Space,
    tuning: PlayerTuning,
    move_tables: Mapping[WeaponType, MoveTable],
    pixels_per_unit: float,
    signals: ArenaSignals,
) -> Arena:
    """Populate `space` and a new scene with the stage, the two players and the weapon spawners.

    Insertion order into the scene is the render and process order, and the random calls must stay in
    this sequence to keep seeded matches reproducible.
    """
    _disable_player_collisions(space)
    scene = Scene()

    grounds = (Ground(space, 4.5, 1, 10), Ground(space, -4.5, 3, 10))
    for ground in grounds:
        scene.add(ground)

    moving_platform = MovingPlatform(
        space,
        platform_id=MOVING_PLATFORM_ID,
        x=0,
        y=1,
        width=2,
        height=1,
        waypoints=MOVING_PLATFORM_WAYPOINTS,
    )
    scene.add(moving_platform)

    first_starts_right = bool(random.getrandbits(1))
    first_start = [START_X, 0] if first_starts_right else [-START_X, 0]
    second_start = [-START_X, 0] if first_starts_right else [START_X, 0]
    world = PlayerWorld(
        space, tuning, grounds, moving_platform, move_tables, signals.knockout, signals.hit_during_stun
    )
    players = (
        Player(world, 0, start_position=first_start),
        Player(world, 1, start_position=second_start),
    )
    players[0].pair_with(players[1])
    for player in players:
        scene.add(player)

    pool = WeaponPool(space, pixels_per_unit)
    controller = WeaponSpawnController(scene, pool, signals.weapon_drop, signals.weapon_equip)
    for spawner_id, (side, y) in enumerate(SPAWNER_PLACEMENTS):
        pos = [random_spawn_x(side), y]
        cooldown_frames = random.randint(*SPAWNER_COOLDOWN_RANGE)
        controller.add_spawner(
            WeaponSpawner(
                scene,
                pool,
                signals.weapon_equip,
                spawner_id,
                pos,
                side=side,
                cooldown_frames=cooldown_frames,
                despawn_frames=SPAWNER_DESPAWN_FRAMES,
                crowded=controller.is_crowded,
            )
        )
    return Arena(scene, grounds, moving_platform, players, controller)


def _disable_player_collisions(space: pymunk.Space) -> None:
    handler = space.add_collision_handler(PLAYER, PLAYER + 1)
    handler.begin = lambda *_args, **_kwargs: False
