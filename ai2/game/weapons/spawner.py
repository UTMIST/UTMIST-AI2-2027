from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, override

from ai2.game.assets import asset_path
from ai2.game.core.enums import WeaponType
from ai2.game.core.keys import Key
from ai2.game.physics.capsule import CapsuleCollider
from ai2.game.weapons.specs import PICKUP_WEAPONS
from ai2.game.weapons.vfx import SpawnerVFX

if TYPE_CHECKING:
    from collections.abc import Callable

    from ai2.game.core.signal import AgentSignal
    from ai2.game.player.player import Player
    from ai2.game.weapons.pool import WeaponPool
    from ai2.game.weapons.weapon import Weapon
    from ai2.game.world.scene import Scene

PICKUP_KEY = Key.H
PICKUP_CAPSULE_WIDTH = 1.5
SPAWN_X_RANGE = (2.6, 6.5)
SPAWN_JITTER_FRAMES = 350
SPAWNER_VFX_SCALE = 1.25


def random_spawn_x(side: int) -> float:
    """A random x on the given side of the stage (+1 right, -1 left)."""
    return side * random.uniform(*SPAWN_X_RANGE)


class PickupSpawner(ABC):
    """Shared pickup logic; subclasses decide when a pickup is allowed and how it ends."""

    def __init__(
        self,
        scene: Scene,
        pool: WeaponPool,
        equip_signal: AgentSignal,
        spawner_id: int,
        pos: list[float],
        *,
        cooldown_frames: int,
        despawn_frames: int,
    ) -> None:
        self._spawner_id = spawner_id
        self._world_pos = pos
        self._active_weapon: Weapon | None = None
        self._scene = scene
        self._pool = pool
        self._equip_signal = equip_signal
        self._despawn_frames = despawn_frames
        # Drawn for every spawner type: dropped spawners consume the same random numbers as regular ones.
        self._last_spawn_frame = -(cooldown_frames - random.randint(0, SPAWN_JITTER_FRAMES))
        self._vfx: SpawnerVFX | None = None

    @property
    def spawner_id(self) -> int:
        return self._spawner_id

    @property
    def world_pos(self) -> list[float]:
        return self._world_pos

    @property
    def active_weapon(self) -> Weapon | None:
        return self._active_weapon

    @property
    def done(self) -> bool:
        """Finished spawners are pruned by the controller."""
        return False

    @property
    @abstractmethod
    def observation_code(self) -> int:
        """Weapon-type code in the observation: 1 random, 2 spear, 3 hammer."""

    @abstractmethod
    def update(self, current_frame: int) -> None: ...

    @abstractmethod
    def _pickup_enabled(self, player: Player, current_frame: int) -> bool: ...

    @abstractmethod
    def _pickup_pressed(self, player: Player) -> bool: ...

    @abstractmethod
    def _pickup_capsule(self, weapon: Weapon) -> CapsuleCollider: ...

    def try_pick_up(self, player: Player, current_frame: int) -> bool:
        weapon = self._active_weapon
        if weapon is None or not self._pickup_enabled(player, current_frame):
            return False
        if player.weapon != WeaponType.PUNCH:
            return False
        if not self._pickup_pressed(player):
            return False
        if not player.hurtbox_collider.intersects(self._pickup_capsule(weapon)):
            return False

        player.equip(weapon.weapon_type)
        self._equip_signal.emit(agent=player.agent_label)
        if self._vfx is not None:
            self._vfx.hide()
        self.despawn_weapon()
        return True

    def despawn_weapon(self) -> None:
        weapon = self._active_weapon
        if weapon is None:
            return
        self._pool.return_weapon(weapon)
        self._scene.remove(weapon)
        self._active_weapon = None


class WeaponSpawner(PickupSpawner):
    """Respawns a random weapon on one side of the stage after a randomised cooldown."""

    _vfx: SpawnerVFX

    def __init__(
        self,
        scene: Scene,
        pool: WeaponPool,
        equip_signal: AgentSignal,
        spawner_id: int,
        pos: list[float],
        *,
        side: int,
        cooldown_frames: int,
        despawn_frames: int,
        crowded: Callable[[], bool],
    ) -> None:
        super().__init__(
            scene,
            pool,
            equip_signal,
            spawner_id,
            pos,
            cooldown_frames=cooldown_frames,
            despawn_frames=despawn_frames,
        )
        self._side = side
        self._crowded = crowded
        self._base_cooldown_frames = cooldown_frames
        self._cooldown_frames = cooldown_frames
        self._vfx = SpawnerVFX(
            world_pos=self._world_pos,
            animation_folder=asset_path("vfx/spawner"),
            scale=SPAWNER_VFX_SCALE,
        )
        scene.add(self._vfx)
        # Pickup only opens once the spawn animation has played.
        self._pickup_open = False

    @property
    @override
    def observation_code(self) -> int:
        return 1

    @override
    def update(self, current_frame: int) -> None:
        weapon = self._active_weapon
        if weapon is not None and weapon.active:
            if current_frame - self._last_spawn_frame >= self._vfx.animation_steps("spawn"):
                self._pickup_open = True
            if weapon.frames_alive(current_frame) > self._despawn_frames:
                self._vfx.hide()
                self.despawn_weapon()
            return
        cooled_down = current_frame - self._last_spawn_frame >= self._cooldown_frames
        if cooled_down and not self._crowded():
            self._spawn_weapon(current_frame)
            self._pickup_open = False

    def _spawn_weapon(self, current_frame: int) -> None:
        self._world_pos = [random_spawn_x(self._side), self._world_pos[1]]

        weapon_type = PICKUP_WEAPONS[random.randint(0, 1)]
        weapon = self._pool.get_weapon(weapon_type)
        weapon.activate(self._world_pos, current_frame)
        self._active_weapon = weapon
        self._last_spawn_frame = current_frame

        self._scene.add(weapon)

        self._vfx.move_to((float(self._world_pos[0]), float(self._world_pos[1])))
        self._vfx.show_spawn()

    @override
    def despawn_weapon(self) -> None:
        if self._active_weapon is None:
            return
        self._cooldown_frames = random.randint(
            int(self._base_cooldown_frames * 0.5), int(self._base_cooldown_frames * 1.5)
        )
        super().despawn_weapon()

    @override
    def _pickup_enabled(self, player: Player, current_frame: int) -> bool:
        return self._pickup_open

    @override
    def _pickup_pressed(self, player: Player) -> bool:
        return player.is_holding(PICKUP_KEY)

    @override
    def _pickup_capsule(self, weapon: Weapon) -> CapsuleCollider:
        return CapsuleCollider(
            center=(float(weapon.world_pos[0]), float(weapon.world_pos[1])),
            width=PICKUP_CAPSULE_WIDTH,
            height=0.83,
        )

    @override
    def try_pick_up(self, player: Player, current_frame: int) -> bool:
        picked_up = super().try_pick_up(player, current_frame)
        if picked_up:
            self._last_spawn_frame = current_frame
        return picked_up
