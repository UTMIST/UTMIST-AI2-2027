from __future__ import annotations

from typing import TYPE_CHECKING

from ai2.game.core.enums import Facing, WeaponType
from ai2.game.player.states import AttackState
from ai2.game.weapons.dropped import DroppedWeaponSpawner
from ai2.game.weapons.spawner import PICKUP_KEY

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ai2.game.core.signal import AgentSignal
    from ai2.game.player.player import Player
    from ai2.game.weapons.pool import WeaponPool
    from ai2.game.weapons.spawner import PickupSpawner
    from ai2.game.world.scene import Scene

DROPPED_LIFETIME_FRAMES = 250
PICKUP_LOCK_FRAMES = 15
MAX_SPAWNERS_FOR_RESPAWN = 2


class WeaponSpawnController:
    """Owns the spawners: drops held weapons, lets players pick weapons up, retires finished spawners."""

    def __init__(
        self, scene: Scene, pool: WeaponPool, drop_signal: AgentSignal, equip_signal: AgentSignal
    ) -> None:
        self._spawners: list[PickupSpawner] = []
        self._scene = scene
        self._pool = pool
        self._drop_signal = drop_signal
        self._equip_signal = equip_signal
        self._next_spawner_id = 0
        # Frame until which an agent may not pick up: stops the key press that dropped a weapon re-taking it.
        self._pickup_locks: dict[int, int] = {}

    @property
    def spawners(self) -> Sequence[PickupSpawner]:
        return self._spawners

    def add_spawner(self, spawner: PickupSpawner) -> None:
        self._spawners.append(spawner)
        self._next_spawner_id = max(self._next_spawner_id, spawner.spawner_id + 1)

    def is_crowded(self) -> bool:
        """Whether there are too many spawners for a regular spawner to respawn its weapon."""
        return len(self._spawners) > MAX_SPAWNERS_FOR_RESPAWN

    def pickup_unlocked(self, agent_id: int, current_frame: int) -> bool:
        return current_frame >= self._pickup_locks.get(agent_id, -1)

    def process(self, players: Sequence[Player], current_frame: int) -> None:
        self._drop_held_weapons(players, current_frame)
        self._try_pick_up_all(players, current_frame)
        self._update(current_frame)

    def _update(self, current_frame: int) -> None:
        for spawner in self._spawners:
            spawner.update(current_frame)
        self._spawners = [s for s in self._spawners if not s.done]

    def _try_pick_up_all(self, players: Sequence[Player], current_frame: int) -> None:
        for spawner in self._spawners:
            for player in players:
                if not isinstance(player.state, AttackState):
                    spawner.try_pick_up(player, current_frame)

    def _drop_held_weapons(self, players: Sequence[Player], current_frame: int) -> None:
        for player in players:
            if isinstance(player.state, AttackState) or not player.just_pressed(PICKUP_KEY):
                continue
            if player.weapon != WeaponType.PUNCH:
                self._drop(player, current_frame)

    def _drop(self, player: Player, current_frame: int) -> None:
        flipped = player.facing == Facing.LEFT
        position = player.held_weapon_position()
        weapon = player.drop_weapon()
        spawner_id = self._next_spawner_id
        self._next_spawner_id += 1
        self._spawners.append(
            DroppedWeaponSpawner(
                self._scene,
                self._pool,
                self._equip_signal,
                spawner_id,
                list(position),
                weapon_type=weapon,
                pickup_allowed=self.pickup_unlocked,
                lifetime_frames=DROPPED_LIFETIME_FRAMES,
                flipped=flipped,
            )
        )
        self._pickup_locks[player.agent_id] = current_frame + PICKUP_LOCK_FRAMES
        self._drop_signal.emit(agent=player.agent_label)
