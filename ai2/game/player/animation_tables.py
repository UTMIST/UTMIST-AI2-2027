from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from ai2.game.core.enums import MoveType, WeaponType


@dataclass(frozen=True, slots=True)
class Seeded:
    """One of several animations, picked by the attack state's random seed."""

    options: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Phased:
    """One animation for a cast's startup frames and another for its attack frames."""

    startup: str
    active: str


AttackFrame = str | Seeded | Phased
# Either one animation for the whole move, or one per power of the move, keyed by power id.
AttackAnimation = AttackFrame | Mapping[int, AttackFrame]
AttackAnimations = Mapping[MoveType, tuple[str, AttackAnimation]]

_UNARMED: Final[AttackAnimations] = {
    MoveType.NLIGHT: ("idle", "unarmednlightfinisher"),
    MoveType.DLIGHT: ("idle", "unarmeddlight"),
    MoveType.SLIGHT: ("alpunch", "unarmedslight"),
    MoveType.NSIG: (
        "alup",
        {
            28: "unarmednsig_held",
            29: Seeded(("unarmednsig_paper", "unarmednsig_rock", "unarmednsig_scissors")),
        },
    ),
    MoveType.DSIG: ("idle", {26: "unarmeddsig_held", 27: "unarmeddsig_end"}),
    MoveType.SSIG: ("alssig", {21: "unarmedssig_held", 22: "unarmedssig_end"}),
    MoveType.NAIR: ("alup", "unarmednlightnofinisher"),
    MoveType.DAIR: ("alpunch", "unarmeddair"),
    MoveType.SAIR: ("alpunch", "unarmedsair"),
    MoveType.RECOVERY: ("alup", "unarmedrecovery"),
    MoveType.GROUNDPOUND: (
        "algroundpound",
        {
            16: Phased("unarmedgp", "unarmedgp_held"),
            17: "unarmedgp_end",
            18: "unarmedgp_end",
            19: "unarmedgp_end",
        },
    ),
}

_SPEAR: Final[AttackAnimations] = {
    MoveType.NLIGHT: ("idle", "spearnlight"),
    MoveType.DLIGHT: ("idle", "speardlight"),
    MoveType.SLIGHT: ("alpunch", "spearslight"),
    MoveType.NSIG: ("alup", "spearnsig"),
    MoveType.DSIG: ("idle", "speardsig"),
    MoveType.SSIG: ("alssig", "spearssig"),
    MoveType.NAIR: ("alup", "spearnair"),
    MoveType.DAIR: ("alpunch", "speardair"),
    MoveType.SAIR: ("alpunch", "spearsair"),
    MoveType.RECOVERY: ("alup", "spearrecovery"),
    MoveType.GROUNDPOUND: ("algroundpound", "speargroundpound"),
}

# The hammer reuses its dsig animation for SSIG and its nair animation for RECOVERY.
_HAMMER: Final[AttackAnimations] = {
    MoveType.NLIGHT: ("idle", "hammernlight"),
    MoveType.DLIGHT: ("idle", "hammerdlight"),
    MoveType.SLIGHT: ("alpunch", "hammerslight"),
    MoveType.NSIG: ("alup", "hammernsig"),
    MoveType.DSIG: ("idle", "hammerdsig"),
    MoveType.SSIG: ("alssig", "hammerdsig"),
    MoveType.NAIR: ("alup", "hammernair"),
    MoveType.DAIR: ("alpunch", "hammerdair"),
    MoveType.SAIR: ("alpunch", "hammersair"),
    MoveType.RECOVERY: ("alup", "hammernair"),
    MoveType.GROUNDPOUND: ("algroundpound", "hammergp"),
}

ATTACK_ANIMATIONS: Final[Mapping[WeaponType, AttackAnimations]] = {
    WeaponType.PUNCH: _UNARMED,
    WeaponType.SPEAR: _SPEAR,
    WeaponType.HAMMER: _HAMMER,
}
