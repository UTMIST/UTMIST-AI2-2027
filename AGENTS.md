# Working on this repository

Guidance for coding agents (and humans) changing this codebase. Read `ARCHITECTURE.md` for the
module map before editing; this file is about *how* to change things. Python 3.12, managed with uv.

## Commands

```bash
uv sync                           # create .venv (Python 3.12) with all dependencies
uv run pytest                     # full test suite (~30 s); must be green before you finish
uv run ruff check .               # lint (rules in pyproject.toml)
uv run ruff format --check .      # formatting; `uv run ruff format .` fixes it
uv run mypy ai2                   # typing; every function must be annotated
```

Scripts that open a window or record video run headless with
`SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy`; the tests set this themselves. CI
(`.github/workflows/ci.yaml`) runs `uv sync --locked` and the four checks above, nothing else.

## Engineering rules

**Behaviour is frozen unless the task says otherwise.** `tests/golden` replays recorded matches
and compares every observation, reward and signal. Game mechanics, the observation/action
layout, and the order of calls into the global `random` module must not change in a refactor.
If a mechanics change is intended, re-record the fixtures (`uv run python -m tests.golden.record`)
and say so explicitly in your summary. Never re-record to make a failing golden test pass without
knowing why it failed.

**Modularity**
- One responsibility per module, one concept per class. If a file needs section headers, split it.
- Respect the layering in `ARCHITECTURE.md` (`game` < `agents` < `training` < `match` < `tournament` < `user`).
  Lower layers never import higher ones. A
  type-only back-reference goes under `if TYPE_CHECKING:`; a runtime one means the design is wrong
  — inject the dependency instead.
- Use the patterns already in place instead of inventing parallel mechanisms:
  State (player states), Factory/registry (`PlayerStates`, move tables, `WeaponPool`), Observer
  (`Signal`), Strategy (`Opponent`, `RewardTerm`, injected `MatchPlayer`), Object Pool (weapons),
  Template Method (`Agent`, `TrainableAgent`, `PickupSpawner`), Protocol-based injection (`Combatant`,
  `AgentSignal`, `AgentEnv`). Add a pattern only where it removes duplication or a conditional chain.

**Encapsulation**
- Attributes are private (`_name`) unless another class genuinely needs them; expose read access
  with properties, behaviour with methods. Do not reach through objects (`a.b.c.d = ...`).
- No `hasattr`/`getattr` probing for attributes that a class could simply declare.
- No module-level side effects (I/O, pygame calls, prints) at import time.

**Simplicity**
- No dead code, commented-out code, unused parameters, or duplicate implementations.
- If a shorter construct gives the identical result and reads at least as well, use it.
- Comments explain a non-obvious *why*; never narrate what the code does. Public classes and
  functions get a one-line docstring only when the name and signature do not already say it.

**Typing and style**
- Every function is fully annotated (parameters and return). Use `X | None`, built-in generics,
  `collections.abc`, `Self`, and precise types — `Any` only at untyped library boundaries.
- PEP 8 names; `UPPER_SNAKE_CASE` module constants; `Enum`s instead of magic strings/ints;
  `dataclass` for plain data; `pathlib.Path` for paths; `logging` (never `print`) in `ai2/`.
- Packages export their public API through `__all__` in `__init__.py`. No star imports.
- No mutable default arguments, bare `except`, or `assert` for runtime validation.

**Dependencies**
- Do not add a dependency without removing the need for one; every entry in `pyproject.toml`
  must be imported somewhere. `ai2.game` must stay free of torch and SB3 imports; device choice lives only in `ai2/agents/device.py`; `ai2.tournament` must not import
  or assume any backend, so a backend passes in what it needs (paths, callables).
- No import cycles. Update `uv.lock` with `uv lock` whenever `pyproject.toml` changes.

**Tests**
- Test behaviour that could plausibly break and would matter: mechanics, state transitions,
  reward maths, bracket logic, path resolution. Do not test getters, dataclass fields,
  constants, or that a mock was called.
- Tests run headless (`tests/conftest.py` sets the SDL dummy drivers) and never touch the network.
- Put a test next to the code it covers (`tests/<package>/`); fix the cause, not the test, when a
  golden test fails.

## Where things go

| Change | Touch | Test |
| --- | --- | --- |
| Game object (stage piece, hazard) | subclass `GameObject` in `ai2/game/world/`; add it in `build_arena` (insertion order is process and render order, and `random` call order must stay stable) | `tests/game`; re-record golden if the simulation changes |
| Player state | class in `player/states/{ground,air,attack}.py` with a unique `observation_index`; add a field to `PlayerStates`; route transitions from the states that enter it; widen the `state` bound in `observation.py` if the index exceeds 12 | `tests/game/test_player_states.py` |
| Weapon | `WeaponType`; `PICKUP_LOOKS` and `PICKUP_WEAPONS` in `weapons/specs.py`; move JSON in `assets/moves/<folder>` and the folder in `load_attack_tables`; `ATTACK_ANIMATIONS` in `player/animation_tables.py`; VFX folder and image in assets. `WeaponSpawner` picks with `random.randint(0, 1)` and the observation assumes three weapons, so both need review | `tests/game/test_combat_parsing.py`, `tests/game/test_weapons_flow.py` |
| Reward function | function in `training/reward_functions.py` (signal rewards take `agent: AgentLabel`), export it in `training/__init__.py`, wire it in `user/train_agent.py` | `tests/training/test_reward_functions.py` |
| Built-in agent | subclass `Agent` in `agents/scripted.py` (or `TrainableAgent` in `agents/sb3.py`), export in `agents/__init__.py` | `tests/agents/test_scripted.py`, `test_agent_contract.py` |
| Opponent strategy | subclass `Opponent` in `training/opponents.py` or `training/self_play.py` | `tests/training/test_opponents.py` |
| Anything run in a training worker | must pickle (SB3 uses cloudpickle): build state inside `EnvFactory`, never pass live envs, reward managers or models to `train`; read shared state from disk like `CheckpointDirectory`. A worker also receives the learner's policy class, spaces and `policy_kwargs` (`PolicyBlueprint`), so a custom network must be importable in a fresh interpreter | `tests/training/test_vec_env.py`, `test_worker_rollouts.py`, `test_train.py` |
| Algorithm option that changes how rollouts are collected | `unsupported_in_workers` in `training/collection.py` decides which models workers can collect for; anything else falls back to per-frame collection | `tests/training/test_collection.py`, `test_rollout_worker.py` (must match SB3's `collect_rollouts`) |
| Tournament feature | new module in `ai2/tournament/`; take collaborators as arguments (like `MatchPlayer`); raise a `TournamentError` subclass from `errors.py`; export in `__init__.py` | `tests/tournament` (submission sources live in `submissions.py`) |
| Observation or action layout | `PLAYER_SECTIONS` in `observation.py` or `Key` in `core/keys.py`; this breaks trained models, so say so | golden fixtures |

## Before you finish

- [ ] `uv run pytest` passes; new behaviour has a test that would fail without it.
- [ ] `uv run ruff check .` and `uv run ruff format --check .` are clean.
- [ ] `uv run mypy ai2` is clean.
- [ ] Golden tests untouched; if mechanics changed on purpose, fixtures re-recorded and the summary says so.
- [ ] `ARCHITECTURE.md` module map, `README.md` layout and this file updated if modules, public exports,
      commands or the observation/action layout changed.
- [ ] No dead code, stray prints, commented-out code, or generated files (`*.mp4`, `*.zip`,
      `checkpoints/`) left in the tree.
