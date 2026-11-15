import sys
from pathlib import Path

import pytest

from ai2.agents import ConstantAgent
from ai2.tournament import AgentLoadError, load_agent_class
from tests.tournament import submissions
from tests.tournament.submissions import write_submission


def owned_by(owner: str) -> str:
    header = "from ai2.agents import ConstantAgent\n\nclass SubmittedAgent(ConstantAgent):\n"
    return f"{header}    owner = {owner!r}\n"


def test_loads_submitted_agent(tmp_path: Path) -> None:
    agent_class = load_agent_class(write_submission(tmp_path / "alice", owned_by("alice")))
    assert issubclass(agent_class, ConstantAgent) and agent_class().owner == "alice"  # type: ignore[attr-defined]


def test_same_basename_in_different_directories_does_not_shadow(tmp_path: Path) -> None:
    alice = write_submission(tmp_path / "alice", owned_by("alice"))
    bob = write_submission(tmp_path / "bob", owned_by("bob"))
    first, second = load_agent_class(alice), load_agent_class(bob)
    assert (first.owner, second.owner) == ("alice", "bob")  # type: ignore[attr-defined]
    assert first is not second


def test_missing_class_is_an_error(tmp_path: Path) -> None:
    path = write_submission(tmp_path / "carol", "class Other:\n    pass\n")
    with pytest.raises(AgentLoadError, match="SubmittedAgent"):
        load_agent_class(path)


def test_a_class_that_is_not_an_agent_is_rejected_and_not_left_imported(tmp_path: Path) -> None:
    before = set(sys.modules)
    with pytest.raises(AgentLoadError, match="subclass of Agent"):
        load_agent_class(write_submission(tmp_path / "erin", submissions.NOT_AN_AGENT))
    assert set(sys.modules) == before


@pytest.mark.parametrize(
    ("source", "message"),
    [(submissions.FAILS_ON_IMPORT, "import boom"), (submissions.EXITS_ON_IMPORT, "SystemExit")],
)
def test_a_submission_that_fails_or_exits_while_importing_is_a_load_error(
    tmp_path: Path, source: str, message: str
) -> None:
    before = set(sys.modules)
    with pytest.raises(AgentLoadError, match=message):
        load_agent_class(write_submission(tmp_path / "dave", source))
    assert set(sys.modules) == before


def test_a_missing_file_is_a_load_error(tmp_path: Path) -> None:
    with pytest.raises(AgentLoadError, match="not found"):
        load_agent_class(tmp_path / "nobody" / "my_agent.py")
