import pytest
import torch

from ai2.game import WarehouseBrawl


@pytest.fixture
def env() -> WarehouseBrawl:
    return WarehouseBrawl()


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training tests behave the same on a laptop with an accelerator as on CI."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
