<img alt="UTMIST AI^2 2027" src="./docs/banner.svg">
<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="#write-your-agent"><strong>Write your agent</strong></a> ·
  <a href="./ARCHITECTURE.md"><strong>Architecture</strong></a> ·
  <a href="./AGENTS.md"><strong>Contribution rules</strong></a>
</p>
<p align="center">
  <strong>Start from <a href="./user/my_agent.py">user/my_agent.py</a> and <a href="./user/train_agent.py">user/train_agent.py</a></strong>
</p>

<br>

Welcome to UTMIST AI^2 2027, a 1v1 platform-fighter reinforcement-learning environment. Two agents fight on a stage with a moving platform and weapon pickups; each sees a 64-value observation and presses a 10-key action vector.

This repository holds:

- `ai2` — the game engine, built-in agents, a self-play training loop on Stable-Baselines3, match runners and the tournament toolkit
- `user` — a starter kit for writing, training and playing against your own agent

<p align="center">
  <img alt="A match between two agents" src="./docs/aisquaredv4.gif" width="640">
</p>

## Table of Contents
- [Highlights](#highlights)
- [Quick start](#quick-start)
- [About this repository](#about-this-repository)
- [Setup](#setup)
- [Train an agent](#train-an-agent)
- [Play and record matches](#play-and-record-matches)
- [Run a match from code](#run-a-match-from-code)
- [Write your agent](#write-your-agent)
- [Tournament submission](#tournament-submission)
- [Contributing](#contributing)

### Highlights

- **Self-play training:** `user.train_agent` trains a PPO agent against a mix of its own past checkpoints, `BasedAgent` and `ConstantAgent`, and resumes from the latest checkpoint of the run.
- **Named observations and actions:** Read the 64-value observation by section name and build the 10-key action by key name instead of indexing raw vectors.
- **Configurable rewards:** Combine weighted per-step terms with one-off rewards fired by game signals such as wins, knockouts and weapon pickups.
- **Scripted or learned agents:** Implement `predict(obs) -> action` by hand, or subclass a Stable-Baselines3 agent.
- **Human vs. agent play:** Fight your agent with the keyboard in a window, or record a match to video.
- **Frozen game mechanics:** Golden-master tests replay recorded matches and compare every observation, reward and signal.

### Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync

# train with self-play; checkpoints go to checkpoints/experiment_9/
uv run python -m user.train_agent

# copy a checkpoint to where the match scripts look for it
cp checkpoints/experiment_9/rl_model_<steps>_steps.zip rl-model.zip

# play against your agent with the keyboard
uv run python -m user.pvp_match

# record your agent against BasedAgent to demo_match.mp4
uv run python -m user.demo_match
```

[Learn more below.](#train-an-agent)

## About this repository

- **Engine:**
  - [`ai2/game`](ai2/game) — stage, players, combat, weapons, rendering, observation and action spaces
- **Agents:**
  - [`ai2/agents`](ai2/agents) — the `Agent` contract, scripted agents and Stable-Baselines3 agents
- **Training:**
  - [`ai2/training`](ai2/training) — self-play environment, rewards, opponents, checkpoints and `train()`
- **Matches and tournaments:**
  - [`ai2/match`](ai2/match) — `run_match`, `run_real_time_match` and video recording
  - [`ai2/tournament`](ai2/tournament) — submission loading, validation, battles, brackets and Elo
- **Starter kit:**
  - [`user`](user) — `my_agent`, `train_agent`, `demo_match` and `pvp_match`
- **Tests:**
  - [`tests`](tests) — unit tests and golden-master replays

[`ARCHITECTURE.md`](ARCHITECTURE.md) has the module map, the engine design and the public API.

## Setup

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

### Installation

```bash
git clone https://github.com/UTMIST/UTMIST-AI2-2027.git
cd UTMIST-AI2-2027
uv sync
```

> [!NOTE]
> To run any script without a display or sound device, prefix it with `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy`.

## Train an agent

Train an agent with self-play. It saves checkpoints to `checkpoints/experiment_9/` every 100,000 steps and when you stop it with Ctrl-C:

```bash
uv run python -m user.train_agent
```

Re-running continues from the latest checkpoint of the run. The `__main__` block of [`user/train_agent.py`](user/train_agent.py) sets the checkpoint folder, run name, save frequency and the mix of opponents (self-play checkpoints, `BasedAgent`, `ConstantAgent`).

### Speed: cores and device

- `NUM_ENVS` in `user/train_agent.py` is the number of game copies collecting experience, each in its own process. Every update the copies receive the current weights, each plays its share of the rollout with its own copy of the model, and they send back the finished trajectories before the model is updated; PPO and A2C collect this way. Recurrent policies, gSDE and off-policy algorithms keep the model in the main process and predict every frame for all copies (`train(..., collection=CollectionMode.PER_FRAME)` forces that too); the log says which mode runs. `NUM_ENVS` defaults to your core count minus one; `1` runs everything in one process. On a 10-core Apple M-series machine 9 copies reached about 9,300 environment steps per second including updates, against 3,300 with one copy and about 6,500 when the main process predicts every frame.
- `n_steps` in the model settings is the number of steps in one update *across all copies*, so more copies make an update faster, not larger. Each copy runs `n_steps // NUM_ENVS` steps. `batch_size` is the minibatch size within that rollout.
- `DEVICE` is where the model runs. It is `"cpu"` because this small network is much faster there (on an Apple M-series chip MPS was about 8x slower); `None` picks CUDA, else Apple MPS, else CPU, which pays off with a much larger network. An accelerator that is not present raises an error.
- You can resume a run with a different `NUM_ENVS`; checkpoints are still named by the model's step count, whichever way experience was collected.
- Opponents, including self-play checkpoints, always run on the CPU inside the worker processes.

## Play and record matches

Play against your agent with the keyboard (WASD, space, H, J, K, L, G) in a window:

```bash
uv run python -m user.pvp_match
```

Record your agent against the built-in `BasedAgent` to `demo_match.mp4`:

```bash
uv run python -m user.demo_match
```

> [!NOTE]
> `pvp_match` and `demo_match` build `SubmittedAgent()` without a checkpoint path, which looks for `rl-model.zip` in the current directory. Without that file they stop with `ModelNotFoundError`. Copy a checkpoint there (`cp checkpoints/experiment_9/rl_model_<steps>_steps.zip rl-model.zip`) or pass `file_path="..."` to `SubmittedAgent` in the script.

## Run a match from code

```python
from ai2.agents import BasedAgent, ConstantAgent
from ai2.game import FPS
from ai2.match import run_match

stats = run_match(BasedAgent(), ConstantAgent(), max_timesteps=FPS * 30, seed=0)
print(stats.player1_result, stats.player1, stats.player2)
```

`run_match` accepts agent instances or zero-argument factories, an optional `video_path`, and returns `MatchStats` (time, damage and lives for both players, player 1's `Result`).

## Write your agent

[`user/my_agent.py`](user/my_agent.py) defines `SubmittedAgent`, the class everything else in `user/` uses.

### Scripted agent

Subclass `Agent` and implement `predict(obs) -> action`. Read the observation by name with `self.obs_helper.get_section(obs, "player_pos")` and build the action with `self.act_helper.press_keys(["a", "j"])`. `ai2.agents.BasedAgent` is an example.

### Learned agent

Subclass `TrainableAgent`, or `CustomAgent` as the template does (PPO with the `MLPExtractor` network). The template loads its model in one of three ways:

- `SubmittedAgent(fresh=True)` — starts an untrained model
- `SubmittedAgent(file_path=...)` — loads a checkpoint
- `SubmittedAgent()` — loads the file named by `MODEL_DRIVE_ID` (a public Google Drive file id) or `rl-model.zip`

### Rewards

Shape the reward in `gen_reward_manager()` in [`user/train_agent.py`](user/train_agent.py):

- `RewardTerm` — a weighted per-step term
- `SignalSubscription` — a one-off reward fired by a game signal (`SignalName.WIN`, `KNOCKOUT`, `HIT_DURING_STUN`, `WEAPON_EQUIP`, `WEAPON_DROP`)

The functions in `ai2.training` are examples; any function of the environment works. The observation and action layouts are listed in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Tournament submission

Submission, validation and tournament runs are handled by a separate service that is not part of this repository. It imports `ai2.tournament` to load a single-file submission (the `SubmittedAgent` in your `my_agent.py`) and play it.

To check a file locally, run:

```bash
uv run python -m ai2.tournament validate --agent user/my_agent.py
```

It plays the agent against a passive opponent and, for a learned agent, needs `rl-model.zip` next to `my_agent.py`.

## Contributing

Contribution rules are in [`AGENTS.md`](AGENTS.md). Before opening a pull request, run:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy ai2
```

Game mechanics are frozen by `tests/golden`, which replays recorded matches and compares every observation, reward and signal.
