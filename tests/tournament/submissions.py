"""Source text of submission files used by the tournament tests."""

from pathlib import Path

SCRIPTED = """
from ai2.agents import Agent

class SubmittedAgent(Agent):
    def predict(self, obs):
        return self.act_helper.zeros()
"""

CRASHES_IN_PREDICT = """
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def predict(self, obs):
        raise RuntimeError("predict boom")
"""

EXITS_IN_PREDICT = """
import sys
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def predict(self, obs):
        sys.exit(3)
"""

RETURNS_WRONG_SHAPE = """
import numpy as np
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def predict(self, obs):
        return np.zeros(3)
"""

RETURNS_STRINGS = """
import numpy as np
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def predict(self, obs):
        return np.array(["x"] * 10)
"""

RETURNS_NAN = """
import numpy as np
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def predict(self, obs):
        return np.full(10, np.nan)
"""

CRASHES_IN_RESET = """
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def reset(self):
        raise RuntimeError("reset boom")
"""

CRASHES_IN_INIT = """
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def __init__(self):
        raise RuntimeError("init boom")
"""

CRASHES_WHEN_BOUND = """
from ai2.agents import ConstantAgent

class SubmittedAgent(ConstantAgent):
    def _initialize(self):
        raise RuntimeError("bind boom")
"""

NOT_AN_AGENT = "class SubmittedAgent:\n    pass\n"
EXITS_ON_IMPORT = "raise SystemExit(1)\n"
FAILS_ON_IMPORT = "raise RuntimeError('import boom')\n"


def write_submission(directory: Path, source: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "my_agent.py"
    path.write_text(source)
    return path
