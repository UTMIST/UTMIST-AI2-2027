"""Weighted reward terms evaluated every step or fired by game signals."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from ai2.game import SignalName, WarehouseBrawl


@dataclass(frozen=True)
class RewardTerm:
    """`func(env, **params) * weight`; terms with zero weight are skipped."""

    func: Callable[..., float]
    weight: float
    params: dict[str, Any] = field(default_factory=dict)


class SignalSubscription(NamedTuple):
    """Fire `term` each time the environment signal `signal` is emitted."""

    signal: SignalName
    term: RewardTerm


class RewardManager:
    """Sums weighted per-step reward terms and the rewards of signals fired since the last step."""

    def __init__(
        self,
        reward_functions: Mapping[str, RewardTerm] | None = None,
        signal_subscriptions: Mapping[str, SignalSubscription] | None = None,
    ) -> None:
        self._reward_functions = dict(reward_functions or {})
        self._signal_subscriptions = dict(signal_subscriptions or {})
        self._total_reward = 0.0
        self._collected_signal_rewards = 0.0

    @property
    def total_reward(self) -> float:
        return self._total_reward

    def subscribe_signals(self, env: WarehouseBrawl) -> None:
        for subscription in self._signal_subscriptions.values():
            env.signal(subscription.signal).connect(self._signal_handler(subscription.term))

    def process(self, env: WarehouseBrawl) -> float:
        step_reward = sum(
            term.func(env, **term.params) * term.weight
            for term in self._reward_functions.values()
            if term.weight != 0.0
        )
        reward = step_reward + self._collected_signal_rewards
        self._collected_signal_rewards = 0.0
        self._total_reward += reward
        env.show_rewards(0, step_reward, self._total_reward)
        return reward

    def reset(self) -> None:
        self._total_reward = 0.0
        self._collected_signal_rewards = 0.0

    def _signal_handler(self, term: RewardTerm) -> Callable[..., None]:
        def handler(env: WarehouseBrawl, **signal_kwargs: Any) -> None:
            self._collected_signal_rewards += term.func(env, **{**term.params, **signal_kwargs}) * term.weight

        return handler
