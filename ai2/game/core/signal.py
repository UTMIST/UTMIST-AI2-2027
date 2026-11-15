from collections.abc import Callable
from typing import Concatenate, Protocol

from ai2.game.core.enums import AgentLabel


class AgentSignal(Protocol):
    """Where game objects report an event that concerns one side."""

    def emit(self, *, agent: AgentLabel) -> None: ...


class Signal[S]:
    """Observer pattern: handlers are called as ``handler(sender, *args, **kwargs)``."""

    def __init__(self, sender: S) -> None:
        self._handlers: list[Callable[Concatenate[S, ...], None]] = []
        self._sender = sender

    def connect(self, handler: Callable[Concatenate[S, ...], None]) -> None:
        self._handlers.append(handler)

    def emit(self, *args: object, **kwargs: object) -> None:
        for handler in self._handlers:
            handler(self._sender, *args, **kwargs)
