"""Builds the environment and the signal-event recorder shared by recording and replaying."""

import random

from ai2.game import AgentLabel, SignalName, WarehouseBrawl

MATCH_TIMESTEPS = 10**9

type Event = tuple[int, int, int]  # (step, index of the signal in `SignalName`, 1 if it concerns the player)


def instrumented_env(seed: int) -> tuple[WarehouseBrawl, list[Event]]:
    """A seeded environment that appends every game signal to the returned event list."""
    random.seed(seed)
    env = WarehouseBrawl(max_timesteps=MATCH_TIMESTEPS)
    events: list[Event] = []
    for index, name in enumerate(SignalName):
        env.signal(name).connect(
            lambda _env, *, agent, _index=index: events.append(
                (env.steps, _index, int(agent == AgentLabel.PLAYER))
            )
        )
    return env, events
