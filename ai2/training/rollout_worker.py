"""Worker side of rollout collection: an env wrapper playing whole rollouts with its own policy copy."""

import time
from dataclasses import dataclass
from typing import Any

import gymnasium
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.utils import get_schedule_fn, obs_as_tensor

from ai2.agents.lean_policy import LeanActor

CPU = torch.device("cpu")
Weights = dict[str, np.ndarray]


@dataclass(frozen=True)
class Episode:
    reward: float
    length: int
    finished_at: float
    """Wall-clock time (seconds since the epoch)."""


@dataclass(frozen=True)
class Trajectory:
    """What one worker saw in a rollout, one row per frame, in the form SB3's `RolloutBuffer` stores it."""

    observations: np.ndarray
    actions: np.ndarray
    """As sampled by the policy, before clipping to the action space."""
    rewards: np.ndarray
    """Including the time-limit bootstrap."""
    episode_starts: np.ndarray
    values: np.ndarray
    log_probs: np.ndarray
    last_value: float
    last_done: bool
    episodes: list[Episode]


@dataclass(frozen=True)
class PolicyBlueprint:
    """Everything a worker needs to build an empty copy of the learner's policy; weights arrive separately."""

    policy_class: type[ActorCriticPolicy]
    observation_space: spaces.Space[Any]
    action_space: spaces.Space[Any]
    policy_kwargs: dict[str, Any]
    gamma: float

    @classmethod
    def of(cls, model: OnPolicyAlgorithm) -> "PolicyBlueprint":
        policy_class = type(model.policy)
        return cls(
            policy_class, model.observation_space, model.action_space, model.policy_kwargs, model.gamma
        )

    def build(self) -> ActorCriticPolicy:
        """The policy on the CPU in evaluation mode, as `collect_rollouts` leaves it while collecting."""
        policy = self.policy_class(
            self.observation_space, self.action_space, get_schedule_fn(0.0), **self.policy_kwargs
        )
        policy.set_training_mode(False)
        return policy


def policy_weights(policy: torch.nn.Module) -> Weights:
    """The parameters as numpy arrays: they cross a process boundary without torch's shared-memory handles."""
    return {name: tensor.detach().cpu().numpy() for name, tensor in policy.state_dict().items()}


class RolloutEnv(gymnasium.Wrapper[np.ndarray, Any, np.ndarray, Any]):
    """Plays rollouts with a local copy of the policy, keeping the episode going between rollouts.

    `collect_rollout` mirrors `OnPolicyAlgorithm.collect_rollouts` for one env, and the auto-reset and
    time-limit flag of `DummyVecEnv.step_wait`: a finished episode is replaced by a fresh one.
    """

    def __init__(self, env: gymnasium.Env[np.ndarray, Any]) -> None:
        super().__init__(env)
        self._blueprint: PolicyBlueprint | None = None
        self._policy: ActorCriticPolicy | None = None
        self._actor: LeanActor | None = None
        self._obs: np.ndarray | None = None
        self._episode_start = True
        self._episode_reward = 0.0
        self._episode_length = 0

    def load_policy(self, blueprint: PolicyBlueprint) -> None:
        self._blueprint = blueprint
        self._policy = blueprint.build()
        self._actor = LeanActor.for_policy(self._policy)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._start_episode(obs)
        return obs, info

    def collect_rollout(self, weights: Weights, steps: int) -> Trajectory:
        policy, gamma = self._policy_with(weights)
        observations, actions, rewards, starts, values, log_probs = [], [], [], [], [], []
        episodes: list[Episode] = []
        obs = self._obs if self._obs is not None else self.reset()[0]
        done = False
        for _ in range(steps):
            sampled, value, log_prob = self._act(policy, obs)
            new_obs, reward, terminated, truncated, _ = self.env.step(self._for_env(policy, sampled)[0])
            done = terminated or truncated
            self._episode_reward += float(reward)
            self._episode_length += 1

            if truncated and not terminated:  # OnPolicyAlgorithm.collect_rollouts: bootstrap a time limit
                terminal_obs = policy.obs_to_tensor(new_obs)[0]
                with torch.no_grad():
                    reward = np.float32(reward) + np.float32(
                        gamma * policy.predict_values(terminal_obs)[0].item()
                    )
            observations.append(obs)
            actions.append(sampled[0])
            rewards.append(reward)
            starts.append(self._episode_start)
            values.append(value)
            log_probs.append(log_prob)

            self._episode_start = done
            if done:
                episodes.append(Episode(self._episode_reward, self._episode_length, time.time()))
                new_obs, _ = self.env.reset()
                self._episode_reward, self._episode_length = 0.0, 0
            obs = new_obs
        self._obs = obs

        with torch.no_grad():
            last_value = policy.predict_values(obs_as_tensor(obs[None], CPU))
        return Trajectory(
            np.stack(observations),
            np.stack(actions),
            np.array(rewards, dtype=np.float32),
            np.array(starts, dtype=bool),
            np.array(values, dtype=np.float32),
            np.array(log_probs, dtype=np.float32),
            last_value.item(),
            done,
            episodes,
        )

    def _act(self, policy: ActorCriticPolicy, obs: np.ndarray) -> tuple[np.ndarray, float, float]:
        if self._actor is not None:
            return self._actor.act_with_value(obs)
        with torch.no_grad():
            action, value, log_prob = policy(obs_as_tensor(obs[None], CPU))
        return action.cpu().numpy(), value.item(), log_prob.item()

    def _policy_with(self, weights: Weights) -> tuple[ActorCriticPolicy, float]:
        if self._policy is None or self._blueprint is None:
            raise RuntimeError("load_policy() must be called before collect_rollout()")
        self._policy.load_state_dict({name: torch.from_numpy(array) for name, array in weights.items()})
        return self._policy, self._blueprint.gamma

    def _start_episode(self, obs: np.ndarray) -> None:
        self._obs = obs
        self._episode_start = True
        self._episode_reward, self._episode_length = 0.0, 0

    @staticmethod
    def _for_env(policy: ActorCriticPolicy, sampled: np.ndarray) -> np.ndarray:
        """Box actions are clipped (or unscaled when squashed) for the env; the buffer keeps the sample."""
        space = policy.action_space
        if not isinstance(space, spaces.Box):
            return sampled
        if policy.squash_output:
            return policy.unscale_action(sampled)
        return np.clip(sampled, space.low, space.high)
