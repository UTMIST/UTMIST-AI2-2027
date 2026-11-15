import pytest

from ai2.game import WarehouseBrawl
from ai2.training import SelfPlayWarehouseBrawl


@pytest.fixture(scope="module")
def env() -> WarehouseBrawl:
    return WarehouseBrawl()


@pytest.fixture(scope="module")
def gym_env() -> SelfPlayWarehouseBrawl:
    return SelfPlayWarehouseBrawl()
