from __future__ import annotations

import json

from ai2.game.assets import asset_path
from ai2.game.combat.move_manager import Move
from ai2.game.core.enums import MoveType, WeaponType

MOVE_FILE_KEYS = {
    "NLight": MoveType.NLIGHT,
    "DLight": MoveType.DLIGHT,
    "SLight": MoveType.SLIGHT,
    "NSig": MoveType.NSIG,
    "DSig": MoveType.DSIG,
    "SSig": MoveType.SSIG,
    "NAir": MoveType.NAIR,
    "DAir": MoveType.DAIR,
    "SAir": MoveType.SAIR,
    "Recovery": MoveType.RECOVERY,
    "Groundpound": MoveType.GROUNDPOUND,
}

type MoveTable = dict[MoveType, Move]


def load_move_table(folder: str) -> MoveTable:
    """Parse every `<Weapon> <MoveName>.json` in the folder, in sorted filename order."""
    table: MoveTable = {}
    for path in sorted(asset_path(f"moves/{folder}").iterdir()):
        name = path.stem.split(" ")[1]
        if name in MOVE_FILE_KEYS:
            table[MOVE_FILE_KEYS[name]] = Move.from_json(json.loads(path.read_text()))
    return table


def load_attack_tables() -> dict[WeaponType, MoveTable]:
    """The move table of every weapon type."""
    return {
        WeaponType.PUNCH: load_move_table("unarmed"),
        WeaponType.SPEAR: load_move_table("spear"),
        WeaponType.HAMMER: load_move_table("hammer"),
    }
