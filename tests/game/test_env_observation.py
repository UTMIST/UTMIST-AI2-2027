import numpy as np
import pytest

from ai2.game import WarehouseBrawl
from ai2.game.observation import PLAYER_SECTIONS, ObservationContext


@pytest.fixture
def env() -> WarehouseBrawl:
    return WarehouseBrawl()


def test_every_section_reader_fills_exactly_its_slot(env: WarehouseBrawl) -> None:
    context = ObservationContext(env.weapon_controller.spawners, env.moving_platform)

    for section in PLAYER_SECTIONS:
        assert len(section.read(env.players[0], context)) == section.size, section.name


def test_sections_are_perspective_relative(env: WarehouseBrawl) -> None:
    from_first, from_second = env.observe(0), env.observe(1)
    get = env.obs_helper.get_section

    np.testing.assert_array_equal(get(from_first, "player_pos"), get(from_second, "opponent_pos"))
    np.testing.assert_array_equal(get(from_first, "opponent_vel"), get(from_second, "player_vel"))
    np.testing.assert_array_equal(
        get(from_first, "player_pos"), [env.players[0].body.position.x, env.players[0].body.position.y]
    )


def test_spawner_slots_are_empty_before_the_first_spawn(env: WarehouseBrawl) -> None:
    obs = env.observe(0)

    for slot in range(1, 5):
        assert not env.obs_helper.get_section(obs, f"player_spawner_{slot}").any()
