# CLAUDE.md

Follow the rules in @AGENTS.md and navigate with @ARCHITECTURE.md.

Commands used most (Python 3.12, uv):

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy ai2
uv run python -m user.train_agent   # self-play training; add SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy to run headless
```

Game behaviour is frozen by `tests/golden`; do not re-record the fixtures unless mechanics change on purpose.
