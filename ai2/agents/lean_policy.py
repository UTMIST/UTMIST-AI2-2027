"""Acting with a plain SB3 actor-critic policy on one observation, without `predict`'s per-call overhead."""

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.preprocessing import is_image_space
from torch.distributions import Normal


class LeanActor:
    """Draws what `ActorCriticPolicy.predict` and `forward` would for one observation, same RNG state.

    The saving is the distribution object built with argument validation, the redundant preprocessing
    and the autograd bookkeeping. `for_policy` returns None for any policy this does not mirror exactly
    (other action distributions, squashed or image inputs, separate extractors, policy subclasses), which
    callers keep on SB3's own methods.
    """

    def __init__(self, policy: ActorCriticPolicy) -> None:
        self._policy = policy
        action_space = policy.action_space
        if not isinstance(action_space, spaces.Box):
            raise TypeError("LeanActor needs a Box action space")
        self._bounds = (action_space.low, action_space.high)
        self._shape = action_space.shape

    @classmethod
    def for_policy(cls, policy: ActorCriticPolicy) -> "LeanActor | None":
        return cls(policy) if cls._mirrors(policy) else None

    @staticmethod
    def _mirrors(policy: ActorCriticPolicy) -> bool:
        return (
            type(policy) is ActorCriticPolicy
            and isinstance(policy.observation_space, spaces.Box)
            and isinstance(policy.action_dist, DiagGaussianDistribution)
            and not policy.squash_output
            and policy.share_features_extractor
            and not is_image_space(policy.observation_space)
        )

    def act(self, obs: np.ndarray) -> np.ndarray:
        """The action `policy.predict(obs)` returns: sampled, then clipped to the action space."""
        policy = self._policy
        if policy.training:
            policy.set_training_mode(False)
        with torch.inference_mode():
            features = policy.features_extractor(self._tensor(obs))
            mean_actions = policy.action_net(policy.mlp_extractor.forward_actor(features))
            sampled = self._distribution(mean_actions).rsample()
        return np.clip(sampled.cpu().numpy().reshape(self._shape), *self._bounds)

    def act_with_value(self, obs: np.ndarray) -> tuple[np.ndarray, float, float]:
        """What `policy(obs)` returns for one observation: the unclipped sample, its value and log-prob."""
        policy = self._policy
        with torch.inference_mode():
            features = policy.features_extractor(self._tensor(obs))
            latent_pi, latent_vf = policy.mlp_extractor(features)
            value = policy.value_net(latent_vf)
            distribution = self._distribution(policy.action_net(latent_pi))
            sampled = distribution.rsample()
            log_prob = distribution.log_prob(sampled).sum(dim=1)
        return sampled.cpu().numpy(), value.item(), log_prob.item()

    def _tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(obs, device=self._policy.device).float().unsqueeze(0)

    def _distribution(self, mean_actions: torch.Tensor) -> Normal:
        action_std = torch.ones_like(mean_actions) * self._policy.log_std.exp()
        return Normal(mean_actions, action_std, validate_args=False)
