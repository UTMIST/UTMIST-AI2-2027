FPS = 30

PLAYER_CAT = 1 << 0
GROUND_CAT = 1 << 1
WEAPON_CAT = 1 << 2
ALL_CATS = 0xFFFFFFFF

# Collision types; platform n uses PLATFORM + n.
GROUND = 1
PLAYER = 3
PLATFORM = 5

BRAWL_TO_UNITS = 1.024 / 320

# Players are knocked out beyond this distance from the stage centre.
KILL_BOX_HALF_WIDTH = 29.8 // 2
KILL_BOX_HALF_HEIGHT = 16.8 // 2
