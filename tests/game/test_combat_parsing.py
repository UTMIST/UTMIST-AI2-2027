import json

from ai2.game.assets import asset_path
from ai2.game.combat import Cast, CastFrameChanges, CastSpec, Move, load_attack_tables
from ai2.game.core.enums import MoveType

MOVE_FILES = sorted(asset_path("moves").glob("*/*.json"))


def test_every_shipped_move_file_parses_into_a_move() -> None:
    assert len(MOVE_FILES) == 33
    for path in MOVE_FILES:
        move = Move.from_json(json.loads(path.read_text()))
        assert move.powers[move.initial_power_index].casts, path.name


def test_attack_tables_cover_every_move_type_for_each_weapon() -> None:
    for table in load_attack_tables().values():
        assert set(table) == set(MoveType) - {MoveType.NONE}


def test_frame_changes_negate_y_magnitudes_and_keep_absent_changes_none() -> None:
    changes = CastFrameChanges.from_json(
        {
            "frame": 4,
            "casterVelocitySetXY": {"magnitudeX": 3.0, "magnitudeY": 2.0, "activeY": True},
            "hitPosSetXY": {"positionX": 1.0, "positionY": 2.0, "activeX": True},
        }
    )
    assert changes.caster_velocity_set_xy is not None
    assert (changes.caster_velocity_set_xy.magnitude_x, changes.caster_velocity_set_xy.magnitude_y) == (
        3.0,
        -2.0,
    )
    assert changes.caster_velocity_set_xy.active_y and not changes.caster_velocity_set_xy.active_x
    assert changes.hit_pos_set_xy is not None and changes.hit_pos_set_xy.position_y == 2.0
    assert changes.caster_velocity_damp_xy is None
    assert changes.dealt_position_target is None


def test_cast_frame_lookup_uses_engine_frames_and_first_match() -> None:
    cast = Cast(
        CastSpec.from_json(
            {
                "startupFrames": 6,
                "attackFrames": 4,
                "frameChanges": [
                    {"frame": 4, "casterVelocitySet": {"magnitude": 1.0, "active": True}},
                    {"frame": 5, "casterVelocitySet": {"magnitude": 9.0, "active": True}},
                ],
            }
        )
    )
    assert (cast.spec.startup_frames, cast.spec.attack_frames) == (3, 2)
    found = cast.get_frame_changes(2)
    assert found is not None and found.caster_velocity_set is not None
    assert found.caster_velocity_set.magnitude == 1.0
    assert cast.get_frame_changes(0) is None
