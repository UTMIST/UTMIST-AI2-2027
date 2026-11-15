import pytest
import torch

from ai2.agents import SB3Agent, resolve_device
from ai2.training import SelfPlayWarehouseBrawl


def available(monkeypatch: pytest.MonkeyPatch, *, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_the_best_available_device_is_chosen_by_default(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str
) -> None:
    available(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device() == torch.device(expected)
    assert resolve_device("auto") == torch.device(expected)


def test_an_explicit_device_wins_even_when_an_accelerator_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    available(monkeypatch, cuda=True, mps=True)
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("cuda:1") == torch.device("cuda:1")


@pytest.mark.parametrize("requested", ["cuda", "mps"])
def test_an_explicit_accelerator_that_is_missing_is_an_error(
    monkeypatch: pytest.MonkeyPatch, requested: str
) -> None:
    available(monkeypatch, cuda=False, mps=False)
    with pytest.raises(ValueError, match=requested):
        resolve_device(requested)


def test_agents_run_on_the_cpu_unless_a_trainer_moves_them(gym_env: SelfPlayWarehouseBrawl) -> None:
    agent = SB3Agent(model_kwargs={"n_steps": 64, "batch_size": 32}, fresh=True)
    agent.get_env_info(gym_env)
    assert {p.device.type for p in agent.model.policy.parameters()} == {"cpu"}
