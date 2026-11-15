"""Wrapping a submitted agent so that anything it does wrong is attributed to its side."""

from pathlib import Path
from typing import Any

import gymnasium
import numpy as np

from ai2.agents import Agent, AgentEnv, TrainableAgent
from ai2.tournament.agent_loader import load_agent_class
from ai2.tournament.errors import AgentFailureError, AgentLoadError, Side

# Submissions are untrusted: a bare sys.exit() inside one must not end the caller's process either.
_SUBMISSION_ERRORS = (Exception, SystemExit)


class GuardedAgent(Agent):
    """Delegates to `inner` and re-raises whatever it raises as an `AgentFailureError` for `side`."""

    def __init__(self, inner: Agent, side: Side) -> None:
        super().__init__()
        self._inner = inner
        self._side = side

    def get_env_info(self, env: AgentEnv | gymnasium.Wrapper[Any, Any, Any, Any]) -> None:
        try:
            self._inner.get_env_info(env)
        except _SUBMISSION_ERRORS as error:
            raise AgentFailureError(self._side, f"could not prepare for the match: {error!r}") from error
        super().get_env_info(env)

    def reset(self) -> None:
        try:
            self._inner.reset()
        except _SUBMISSION_ERRORS as error:
            raise AgentFailureError(self._side, f"reset failed: {error!r}") from error

    def predict(self, obs: np.ndarray) -> np.ndarray:
        try:
            action = np.asarray(self._inner.predict(obs), dtype=np.float64)
        except _SUBMISSION_ERRORS as error:
            raise AgentFailureError(self._side, f"predict failed: {error!r}") from error
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise AgentFailureError(
                self._side, f"predict returned an invalid action of shape {action.shape} or non-finite values"
            )
        return action


def load_submission(agent_path: Path, side: Side, model_dir: Path | None = None) -> GuardedAgent:
    """Load and construct the `SubmittedAgent` in `agent_path` as a guarded agent for `side`.

    A trainable agent downloads its model into `model_dir`, by default the folder holding the file,
    so submissions never share model files.
    """
    try:
        agent = load_agent_class(agent_path)()
    except AgentLoadError as error:
        raise AgentFailureError(side, str(error)) from error
    except _SUBMISSION_ERRORS as error:
        raise AgentFailureError(side, f"could not construct SubmittedAgent: {error!r}") from error
    if isinstance(agent, TrainableAgent):
        agent.model_dir = model_dir if model_dir is not None else agent_path.resolve().parent
        agent.model_dir.mkdir(parents=True, exist_ok=True)
    return GuardedAgent(agent, side)
