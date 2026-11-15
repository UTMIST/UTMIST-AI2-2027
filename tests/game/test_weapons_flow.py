import random

import numpy as np
import pytest

from ai2.game import AgentLabel, SignalName, WarehouseBrawl, WeaponType
from ai2.game.weapons import DroppedWeaponSpawner
from ai2.game.weapons.controller import PICKUP_LOCK_FRAMES
from ai2.game.weapons.weapon import Weapon

SETTLE_FRAMES = 30


@pytest.fixture
def env() -> WarehouseBrawl:
    random.seed(0)
    return WarehouseBrawl()


def _idle(env: WarehouseBrawl, frames: int) -> None:
    for _ in range(frames):
        env.step({0: env.act_helper.zeros(), 1: env.act_helper.zeros()})


def _press_pickup(env: WarehouseBrawl) -> None:
    actions: dict[int, np.ndarray] = {0: env.act_helper.press_keys("h"), 1: env.act_helper.zeros()}
    env.step(actions)


def test_drop_then_pick_up_again(env: WarehouseBrawl) -> None:
    events: list[tuple[str, AgentLabel]] = []
    env.signal(SignalName.WEAPON_DROP).connect(lambda _env, agent: events.append(("drop", agent)))
    env.signal(SignalName.WEAPON_EQUIP).connect(lambda _env, agent: events.append(("equip", agent)))
    player = env.players[0]
    _idle(env, SETTLE_FRAMES)
    player.equip(WeaponType.HAMMER)

    _press_pickup(env)

    assert events == [("drop", AgentLabel.PLAYER)]
    assert player.weapon == WeaponType.PUNCH
    assert any(isinstance(s, DroppedWeaponSpawner) for s in env.weapon_controller.spawners)

    _idle(env, PICKUP_LOCK_FRAMES)
    _press_pickup(env)

    assert events == [("drop", AgentLabel.PLAYER), ("equip", AgentLabel.PLAYER)]
    assert player.weapon == WeaponType.HAMMER


def test_pickup_lock_blocks_immediate_retake(env: WarehouseBrawl) -> None:
    player = env.players[0]
    _idle(env, SETTLE_FRAMES)
    player.equip(WeaponType.SPEAR)

    _press_pickup(env)
    _idle(env, 1)
    _press_pickup(env)

    assert player.weapon == WeaponType.PUNCH


def test_a_redropped_pooled_weapon_keeps_one_vfx_in_the_scene_until_picked_up() -> None:
    random.seed(1)  # a seed where no regular spawner's weapon lies within reach of the player
    env = WarehouseBrawl()

    def vfx_entries(weapon: Weapon) -> int:
        return sum(entry is weapon.get_vfx() for entry in env.scene._objects)

    def dropped_weapon() -> Weapon:
        (spawner,) = (s for s in env.weapon_controller.spawners if isinstance(s, DroppedWeaponSpawner))
        assert spawner.active_weapon is not None
        return spawner.active_weapon

    player = env.players[0]
    _idle(env, SETTLE_FRAMES)
    player.equip(WeaponType.HAMMER)
    _press_pickup(env)
    first = dropped_weapon()
    assert vfx_entries(first) == 1

    _idle(env, PICKUP_LOCK_FRAMES)
    _press_pickup(env)
    assert player.weapon == WeaponType.HAMMER
    assert vfx_entries(first) == 0

    _idle(env, 1)
    _press_pickup(env)
    assert dropped_weapon() is first
    assert vfx_entries(first) == 1

    _idle(env, PICKUP_LOCK_FRAMES)
    _press_pickup(env)
    assert vfx_entries(first) == 0
