import hashlib
import importlib.util
import sys
from pathlib import Path

from ai2.agents import Agent
from ai2.tournament.errors import AgentLoadError

AGENT_CLASS_NAME = "SubmittedAgent"


def load_agent_class(agent_path: Path) -> type[Agent]:
    """Import `SubmittedAgent` from a file, registering the module under a key unique to that file.

    A successfully loaded module stays in `sys.modules` for the life of the process, one per path.
    """
    path = agent_path.resolve()
    if not path.is_file():
        raise AgentLoadError(f"agent file not found: {path}")
    # Different participants all call their file my_agent.py, so the basename cannot be the key.
    module_name = f"ai2_submission_{hashlib.sha256(str(path).encode()).hexdigest()[:16]}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise AgentLoadError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        # Submissions are untrusted: even a bare exit() at import time must not take the caller down.
        spec.loader.exec_module(module)
        agent_class = getattr(module, AGENT_CLASS_NAME, None)
        if not (isinstance(agent_class, type) and issubclass(agent_class, Agent)):
            raise AgentLoadError(f"{path} does not define {AGENT_CLASS_NAME} as a subclass of Agent")
    except AgentLoadError:
        del sys.modules[module_name]
        raise
    except (Exception, SystemExit) as error:
        del sys.modules[module_name]
        raise AgentLoadError(f"{path} failed to import: {error!r}") from error
    return agent_class
