from __future__ import annotations

from typing import TYPE_CHECKING, override

from ai2.game.core.enums import WeaponType
from ai2.game.physics.capsule import CapsuleCollider
from ai2.game.weapons.spawner import PICKUP_CAPSULE_WIDTH, PICKUP_KEY, PickupSpawner
from ai2.game.weapons.specs import PICKUP_LOOKS

if TYPE_CHECKING:
    from collections.abc import Callable

    from ai2.game.core.signal import AgentSignal
    from ai2.game.player.player import Player
    from ai2.game.weapons.pool import WeaponPool
    from ai2.game.weapons.weapon import Weapon
    from ai2.game.world.scene import Scene

# Never respawns, so the cooldown only feeds the shared random draw in the base class.
NEVER_RESPAWNS = 10**9


class DroppedWeaponSpawner(PickupSpawner):
    """One-shot spawner for a weapon a player let go of; lives for ``lifetime_frames`` and is then pruned."""

    def __init__(
        self,
        scene: Scene,
        pool: WeaponPool,
        equip_signal: AgentSignal,
        spawner_id: int,
        pos: list[float],
        *,
        weapon_type: WeaponType,
        pickup_allowed: Callable[[int, int], bool],
        lifetime_frames: int,
        flipped: bool,
    ) -> None:
        super().__init__(
            scene,
            pool,
            equip_signal,
            spawner_id,
            pos,
            cooldown_frames=NEVER_RESPAWNS,
            despawn_frames=lifetime_frames,
        )
        self._weapon_type = weapon_type
        self._pickup_allowed = pickup_allowed
        self._flipped = flipped
        self._spawned = False
        self._done = False

    @property
    def done(self) -> bool:
        return self._done

    @property
    @override
    def observation_code(self) -> int:
        return PICKUP_LOOKS[self._weapon_type].observation_code

    @override
    def update(self, current_frame: int) -> None:
        weapon = self._active_weapon
        if weapon is not None and weapon.active and self._vfx is not None:
            self._vfx.move_to(weapon.world_pos)
            self._vfx.set_flipped(self._flipped)

        if not self._spawned:
            self._spawn_weapon(current_frame)
            self._spawned = True
            return

        if weapon is not None and weapon.active:
            if weapon.frames_alive(current_frame) >= self._despawn_frames:
                if self._vfx is not None:
                    self._vfx.hide()
                self.despawn_weapon()
                self._done = True
            return

        self._done = True

    def _spawn_weapon(self, current_frame: int) -> None:
        weapon = self._pool.get_weapon(self._weapon_type)
        weapon.activate(self._world_pos, current_frame)
        self._active_weapon = weapon
        self._last_spawn_frame = current_frame

        self._vfx = weapon.get_vfx()
        self._scene.add(self._vfx)
        self._scene.add(weapon)

        self._vfx.move_to((float(self._world_pos[0]), float(self._world_pos[1])))
        self._vfx.show_spawn()

    @override
    def despawn_weapon(self) -> None:
        if self._vfx is not None and self._active_weapon is not None:
            self._scene.remove(self._vfx)
        super().despawn_weapon()

    @override
    def _pickup_enabled(self, player: Player, current_frame: int) -> bool:
        return self._pickup_allowed(player.agent_id, current_frame)

    @override
    def _pickup_pressed(self, player: Player) -> bool:
        return player.just_pressed(PICKUP_KEY)

    @override
    def _pickup_capsule(self, weapon: Weapon) -> CapsuleCollider:
        return CapsuleCollider(
            center=(float(weapon.world_pos[0]), float(weapon.world_pos[1])),
            width=PICKUP_CAPSULE_WIDTH,
            height=weapon.size[1],
        )
