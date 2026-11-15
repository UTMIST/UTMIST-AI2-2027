from enum import Enum, StrEnum, auto


class CameraResolution(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class Result(Enum):
    WIN = 1
    LOSS = 0
    DRAW = 0.5


class MoveType(Enum):
    NONE = auto()  # no move
    NLIGHT = auto()  # grounded light neutral
    DLIGHT = auto()  # grounded light down
    SLIGHT = auto()  # grounded light side
    NSIG = auto()  # grounded heavy neutral
    DSIG = auto()  # grounded heavy down
    SSIG = auto()  # grounded heavy side
    NAIR = auto()  # aerial light neutral
    DAIR = auto()  # aerial light down
    SAIR = auto()  # aerial light side
    RECOVERY = auto()  # aerial heavy neutral and aerial heavy side
    GROUNDPOUND = auto()  # aerial heavy down

    def __int__(self) -> int:
        return self.value

    def __float__(self) -> float:
        return float(self.value)


class WeaponType(StrEnum):
    """What a player wields; the string values are part of the public `Player.weapon` contract."""

    PUNCH = "Punch"
    SPEAR = "Spear"
    HAMMER = "Hammer"

    @property
    def observation_index(self) -> int:
        """Position in the observation's weapon slot: 0 punch, 1 spear, 2 hammer."""
        return tuple(WeaponType).index(self)


class AgentLabel(StrEnum):
    """Which side an environment signal refers to; the values are what reward functions compare against."""

    PLAYER = "player"
    OPPONENT = "opponent"


class SignalName(StrEnum):
    """The environment's signals, reached through `WarehouseBrawl.signal(name)`."""

    KNOCKOUT = "knockout_signal"
    WIN = "win_signal"
    HIT_DURING_STUN = "hit_during_stun"
    WEAPON_DROP = "weapon_drop_signal"
    WEAPON_EQUIP = "weapon_equip_signal"


class Facing(Enum):
    RIGHT = 1
    LEFT = -1

    def __int__(self) -> int:
        return self.value

    def flip(self) -> "Facing":
        return Facing.LEFT if self == Facing.RIGHT else Facing.RIGHT

    def turn_check(self, direction: float) -> bool:
        """Whether moving in ``direction`` means turning away from this facing."""
        return direction * self.value < 0

    @staticmethod
    def from_direction(direction: float) -> "Facing":
        return Facing.RIGHT if direction > 0 else Facing.LEFT
