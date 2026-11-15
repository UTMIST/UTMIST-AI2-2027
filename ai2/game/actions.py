from ai2.game.core.keys import Key
from ai2.game.core.spaces import ActHelper


def build_act_helper() -> ActHelper:
    return ActHelper.from_keys(Key)
