from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Self

import numpy as np
from gymnasium import spaces

from ai2.game.core.keys import Key


@dataclass(frozen=True, eq=False)
class _BoundedVector:
    """Flat vector layout with per-index bounds, shared by actions and observations."""

    low: tuple[float, ...]
    high: tuple[float, ...]

    def get_as_box(self) -> spaces.Box:
        low = np.array(self.low)
        return spaces.Box(low=low, high=np.array(self.high), shape=low.shape, dtype=np.float32)

    def zeros(self) -> np.ndarray:
        return np.zeros(len(self.low))


@dataclass(frozen=True, eq=False)
class ActHelper(_BoundedVector):
    """Binary key vector: each named key owns one index. Immutable, so every agent can share it."""

    sections: Mapping[str, int]

    @classmethod
    def from_keys(cls, keys: Iterable[Key]) -> Self:
        names = [key.lower() for key in keys]
        return cls(
            (0,) * len(names), (1,) * len(names), MappingProxyType({n: i for i, n in enumerate(names)})
        )

    def press_keys(self, keys: Key | Iterable[Key], action: np.ndarray | None = None) -> np.ndarray:
        """Set the given keys in `action` (a new zero vector by default); names are case-insensitive."""
        if isinstance(keys, str):
            keys = [keys]
        if action is None:
            action = self.zeros()

        for key in keys:
            name = key.lower()
            if name not in self.sections:
                raise KeyError(f"Key '{name}' not found in keys: {self.sections.keys()}")
            action[self.sections[name]] = 1
        return action


@dataclass(frozen=True, eq=False)
class ObsHelper(_BoundedVector):
    """Observation vector made of named slices."""

    sections: Mapping[str, tuple[int, int]]

    @classmethod
    def from_sections(cls, sections: Iterable[tuple[str, Sequence[float], Sequence[float]]]) -> Self:
        """Concatenate `(name, low, high)` sections in order."""
        low: list[float] = []
        high: list[float] = []
        slices: dict[str, tuple[int, int]] = {}
        for name, section_low, section_high in sections:
            start = len(low)
            low += section_low
            high += section_high
            slices[name] = (start, len(low))
        return cls(tuple(low), tuple(high), MappingProxyType(slices))

    def get_section(self, obs: np.ndarray, name: str) -> np.ndarray:
        start, end = self.sections[name]
        return obs[start:end]
