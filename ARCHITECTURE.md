# Architecture

UTMIST AI^2 2027 is a 1v1 platform-fighter environment for reinforcement learning. `ai2.game` is the
engine (pygame for drawing, pymunk for physics, Gymnasium-style spaces); `ai2.agents` defines the agent
contract and the built-in agents; `ai2.training` trains an agent by self-play on Stable-Baselines3;
`ai2.match` plays and records matches; `ai2.tournament` loads single-file submissions, validates them,
runs battles and keeps double-elimination brackets and Elo ratings, independent of any backend. `user/`
holds the starter scripts a participant edits.

## Layering

```
user/             starter scripts: my_agent, train_agent, demo_match, pvp_match
  |
ai2.tournament    submission loading, guard, validation/battle pipelines, bracket, Elo, CLI
  |
ai2.match         frame loop, headless runner, real-time window, video, match stats
  |
ai2.training      self-play env, reward manager, opponents, checkpoints, worker processes, train()
  |
ai2.agents        Agent contract, scripted agents, SB3-backed agents, model lookup
  |
ai2.game          engine, observation/action contract, rendering (no torch, no SB3)
```

Import rule: a package imports only from packages below it. The one cross-layer edge worth knowing is
`ai2.match.runner` importing `RewardManager` from `ai2.training` (for the video overlay). Runtime cycles
are not allowed; a type-only back-reference goes under `if TYPE_CHECKING:` and a runtime need is solved
by injecting the dependency (a `Protocol` or a callable).

Inside `ai2.game` the same rule holds, lowest first:

```
core, constants, assets  ->  physics, rendering  ->  world  ->  combat  ->  player  ->  weapons  ->  arena  ->  env
```

## File structure

```
.
├── pyproject.toml, uv.lock, .python-version    dependencies, tool config, Python 3.12 pin
├── README.md, ARCHITECTURE.md, AGENTS.md, CLAUDE.md
├── .github/workflows/ci.yaml                   ruff, format check, mypy, pytest
├── docs/                                       README images
├── ai2/
│   ├── game/                                   the engine
│   │   ├── env.py                              WarehouseBrawl
│   │   ├── arena.py                            build_arena, Arena
│   │   ├── observation.py, actions.py          observation and action layouts
│   │   ├── constants.py, assets.py
│   │   ├── core/                               enums.py, keys.py, signal.py, spaces.py, stats.py
│   │   ├── physics/                            capsule.py, kinematics.py
│   │   ├── rendering/                          camera.py, animation.py, sprites.py, ui.py,
│   │   │                                       debug_overlay.py, key_icon_panel.py, hitbox_drawing.py
│   │   ├── world/                              game_object.py, scene.py, ground.py, moving_platform.py
│   │   ├── combat/                             attack_library.py, move_manager.py, power.py, cast.py,
│   │   │                                       frame_changes.py, frame_effects.py, hitbox.py,
│   │   │                                       hit_log.py, combatant.py
│   │   ├── player/                             player.py, world.py, input.py, move_selection.py,
│   │   │   │                                   tuning.py, animation_tables.py, renderer.py
│   │   │   └── states/                         base.py, ground.py, air.py, attack.py, registry.py
│   │   ├── weapons/                            weapon.py, pool.py, spawner.py, dropped.py,
│   │   │                                       controller.py, specs.py, vfx.py
│   │   └── assets/                             audio/, map/, moves/, sprites/, ui/, vfx/, weapons/
│   ├── agents/                                 base.py, scripted.py, trainable.py, sb3.py,
│   │                                           lean_policy.py, device.py, model_path.py
│   ├── training/                               trainer.py, env.py, rewards.py, reward_functions.py,
│   │                                           opponents.py, self_play.py, checkpoints.py, vec_env.py,
│   │                                           collection.py, rollouts.py, rollout_worker.py
│   ├── match/                                  loop.py, runner.py, realtime.py, stats.py, video.py
│   └── tournament/                             agent_loader.py, guard.py, match_runner.py,
│                                               validation.py, battle.py, bracket.py, elo.py,
│                                               errors.py, cli.py, __main__.py
├── user/                                       my_agent.py, train_agent.py, demo_match.py, pvp_match.py
└── tests/
    ├── conftest.py                             headless SDL drivers
    ├── golden/                                 fixtures/, harness.py, record.py, scripted_fighter.py,
    │                                           test_trajectories.py
    └── game/, agents/, training/, match/, tournament/    one directory per package
```

Every package has an `__init__.py` that re-exports its public names through `__all__`.

## Module map

### ai2.game

| Module | Responsibility |
| --- | --- |
| `env` | `WarehouseBrawl`: `reset`/`step`/`observe`/`render`, the five signals, per-step rewards |
| `arena` | `build_arena`: populates a pymunk space and a `Scene` with stage, players and spawners; `Arena`, `ArenaSignals` |
| `observation` | `PLAYER_SECTIONS` (single source of truth for the observation), `player_obs`, `build_obs_helper` |
| `actions` | `build_act_helper`: one action index per `Key` |
| `constants` | FPS, collision categories and types, unit conversion, kill-box size |
| `assets` | asset paths, `SOUNDTRACK_PATH`, cached `load_image` |
| `core.enums` | `CameraResolution`, `Result`, `MoveType`, `WeaponType`, `AgentLabel`, `SignalName`, `Facing` |
| `core.keys` | `Key` (action layout), `PRESS_THRESHOLD` |
| `core.signal` | `Signal` (observer) and the `AgentSignal` protocol |
| `core.spaces` | `ActHelper` and `ObsHelper`: immutable named layouts over flat Box spaces, built by `from_keys`/`from_sections` |
| `core.stats` | `PlayerStats`, `MatchStats` |
| `physics.capsule` | `CapsuleCollider` overlap test; `move_data_to_world` unit conversion |
| `physics.kinematics` | `move_toward` |
| `world.game_object` | `GameObject`: base with `physics_process` and `render` |
| `world.scene` | `Scene`: ordered game objects, stepped and drawn in insertion order |
| `world.ground`, `world.moving_platform` | static floor; kinematic platform shuttling between two waypoints |
| `combat.attack_library` | loads every weapon's move JSON into a `MoveTable` (`MoveType` to `Move`) |
| `combat.move_manager` | `Move` (parsed move) and `MoveManager` (plays one move for a fighter) |
| `combat.power` | `PowerSpec` (parsed power) and `Power` (a power in play: casts, hit detection, damage, transitions) |
| `combat.cast` | `CastSpec` (parsed cast) and `Cast` (current frame of a cast) |
| `combat.frame_changes`, `combat.frame_effects` | per-frame velocity/position changes as data; `FrameChangeApplier` applies them |
| `combat.hitbox` | `Hitbox` and `CheckPoint` value types |
| `combat.hit_log` | `HitLog`: agents a move has hit |
| `combat.combatant` | `Combatant` protocol: what combat needs from a fighter |
| `player.player` | `Player`: body, state machine, input, damage, stocks, weapon |
| `player.world` | `PlayerWorld`: what both players share (space, tuning, grounds, platform, move tables, signals) |
| `player.input` | `PlayerInputHandler`, `KeyStatus`, `HorizontalState`: key edges from the action vector |
| `player.move_selection` | `MOVE_BY_STATE`: grounded/heavy/direction to `MoveType` |
| `player.tuning` | `PlayerTuning`: movement constants derived from FPS |
| `player.animation_tables` | per-weapon attack animation names |
| `player.renderer` | `PlayerRenderer`: sprites, weapon, hurtbox and hitbox drawing |
| `player.states.base` | `PlayerObjectState`: state base class |
| `player.states.ground`, `.air`, `.attack` | the 13 concrete states |
| `player.states.registry` | `PlayerStates`: one instance of every state per player |
| `weapons.weapon` | `Weapon`: physics body of a pickup on the stage |
| `weapons.pool` | `WeaponPool`: reuses deactivated weapons |
| `weapons.spawner` | `PickupSpawner` (abstract) and `WeaponSpawner` (timed random spawns) |
| `weapons.dropped` | `DroppedWeaponSpawner`: a weapon a player let go of |
| `weapons.controller` | `WeaponSpawnController`: drops, pickups, pruning |
| `weapons.specs` | `PICKUP_LOOKS`: sprite, VFX folder and observation code per weapon |
| `weapons.vfx` | `SpawnerVFX`: spawn/idle effect |
| `rendering.camera` | `Camera`, `RESOLUTION_SIZES`: coordinates to pixels, draws a frame |
| `rendering.animation` | `AnimationSprite2D`: GIF playback |
| `rendering.sprites` | `draw_image` |
| `rendering.ui`, `.debug_overlay`, `.key_icon_panel`, `.hitbox_drawing` | scoreboard, debug text, pressed-key panel, hitbox outlines |

### ai2.agents

| Module | Responsibility |
| --- | --- |
| `base` | `Agent` (abstract contract) and the `AgentEnv` protocol |
| `scripted` | `ConstantAgent`, `RandomAgent`, `BasedAgent`, `ClockworkAgent`, `UserInputAgent` |
| `trainable` | `TrainableAgent`: an agent whose policy is an SB3 model; load, download, new-model flow, `prepare_learning` (reload for another env count or device), `learn` |
| `device` | `resolve_device`: CUDA, else Apple MPS, else CPU, or an explicit override |
| `lean_policy` | `LeanActor`: one-observation action (and value, log-probability) for a plain Gaussian `ActorCriticPolicy`, drawing the same sample from the same torch RNG state as `predict` and `forward` but without their per-call overhead; used by `SB3Agent.predict` and the rollout workers, which keep SB3's own methods for any other policy |
| `sb3` | `SB3Agent` (`n_steps` is the rollout across all envs), `CustomAgent`, `RecurrentPPOAgent` (an `SB3Agent` with LSTM state), `MLPPolicy`, `MLPExtractor` |
| `model_path` | `resolve_model_path`, `download_drive_model`, `ModelNotFoundError` |

### ai2.training

| Module | Responsibility |
| --- | --- |
| `env` | `SelfPlayWarehouseBrawl`: Gymnasium env where player 0 learns against a sampled opponent |
| `rewards` | `RewardTerm`, `SignalSubscription`, `RewardManager` |
| `reward_functions` | ready-made per-step and signal reward functions, `RewardMode` |
| `opponents` | `Opponent` strategy, `AgentOpponent`, `WeightedOpponent`, `OpponentsCfg` |
| `self_play` | `SelfPlayLatest`, `SelfPlayRandom`: opponents loaded from a `CheckpointDirectory` |
| `checkpoints` | `CheckpointDirectory` (disk is the only state; atomic save, rotation), `CheckpointMode`, `SaveHandler` SB3 callback |
| `vec_env` | `EnvFactory`, `WorkerEnvFactory` (shared worker bootstrap), `Workers`, `RolloutWorkers`, `WorkerError`, `build_vec_env`, `build_rollout_workers`: one env in this process or one per worker process |
| `collection` | `CollectionMode`, `choose_collection`, `unsupported_in_workers`: the one place that decides how experience is collected |
| `rollout_worker` | worker side: `RolloutEnv` plays a whole rollout with a local policy copy; `PolicyBlueprint`, `Trajectory`, `Episode`, `policy_weights` |
| `rollouts` | trainer side: `learn_in_workers` (the PPO loop over `RolloutWorkers`) and `fill_buffer` |
| `trainer` | `train`, `TrainLogging`, `plot_results` |

### ai2.match

| Module | Responsibility |
| --- | --- |
| `loop` | `play_episode`: the frame loop shared by headless and real-time matches; a `seed` seeds `random`, numpy and torch |
| `runner` | `run_match`: headless match, optional video and reward overlay |
| `realtime` | `run_real_time_match`: windowed match at game speed |
| `stats` | `match_result`, `collect_match_stats` |
| `video` | `VideoRecorder`: frames to an H.264 mp4 |

### ai2.tournament

| Module | Responsibility |
| --- | --- |
| `agent_loader` | `load_agent_class`: imports `SubmittedAgent` from a file under a per-file module name |
| `guard` | `GuardedAgent`, `load_submission`: attribute any failure of a submission to its side |
| `match_runner` | `MatchSpec`, `MatchPlayer` type, `play_match` |
| `validation` | `ValidationPipeline`: submission versus a passive opponent |
| `battle` | `BattlePipeline`: two submissions, then Elo update |
| `bracket` | `Tournament`, `Match`: double elimination, generic over the competitor type |
| `elo` | `expected_score`, `elo_update` |
| `errors` | `TournamentError` hierarchy, `Side` |
| `cli`, `__main__` | `python -m ai2.tournament validate|battle` |

## Engine runtime model

Ownership: `WarehouseBrawl` holds the pymunk `Space`, the `Scene`, the two `Player`s, the
`MovingPlatform`, the `WeaponSpawnController` and the five `Signal`s. `build_arena` creates everything
except the signals (it receives them as `ArenaSignals`) and returns an `Arena` value that `reset()` unpacks.

- `Scene` is an ordered list of `GameObject`s. Insertion order is both process and render order.
- `PlayerWorld` is a frozen bundle the two players share: space, `PlayerTuning`, grounds, platform, move
  tables and the knockout and hit-during-stun signals. A `Player` reaches the world only through it.
- `Combatant` is the protocol `combat` programs against; `Player` satisfies it, so `combat` never imports `player`.
- `Signal` is a typed observer. `WarehouseBrawl.signal(SignalName)` returns one; handlers receive the
  environment plus keyword arguments, for example `agent=AgentLabel.PLAYER`.

`reset()`: new `pymunk.Space` with gravity, `steps = 0`, `camera.reset`, `build_arena` (draws from the global
`random`: which side player 0 starts on, spawner positions and cooldowns), returns both observations.

`step(action)`, in order:

1. `player.start_frame()` for both players (clears this frame's damage).
2. For each agent: `Player.apply_action` (updates key edges), the centre-seeking movement reward, and the
   win check (below).
3. `scene.physics_process()`: grounds, platform, players (state machines), then weapons and VFX.
4. `space.step(dt)`, `steps += 1`.
5. `weapon_controller.process(players, steps)`: drops, pickups, spawner updates.
6. Reads each player once and returns observations for both agents (own state, then the opponent's), rewards, `terminated`, `truncated` (`steps >= max_timesteps`).

### Player state machine

`PlayerObjectState.physics_process()` returns the next state or `None`. `Player.physics_process` runs the
current state, then on a transition calls `new.reset(old)`, `old.exit()`, `new.enter()`. The base class
checks the kill box (-> `KOState`) and a queued stun (-> `StunState`; a hit while already stunned emits
`hit_during_stun`). `PlayerStates` is a frozen dataclass with one field per state; its fields are the lookup
keys (`player.states.attack`) and `create` instantiates each field's type. Every state declares an
`observation_index`, which is the `state` observation value.

| Group | States (observation index) |
| --- | --- |
| Ground (`ground.py`) | Walking 0, Standing 1, Turnaround 2, Sprinting 4, Dash 9, BackDash 10, KO 11 |
| Air (`air.py`) | AirTurnaround 3, Stun 5, InAir 6, Dodge 7, Taunt 12 |
| Attack (`attack.py`) | Attack 8 |

### Move to hit

Move JSON (`assets/moves/<weapon>/<Weapon> <MoveName>.json`) is parsed once by `load_attack_tables` into
immutable `Move` -> `PowerSpec` -> `CastSpec` (with `Hitbox`, `CheckPoint`, `CastFrameChanges`); asset
frame counts are divided by 2 (assets are authored at 60 fps, the engine runs at 30). In play:

1. `Player.get_move()` maps held keys (`j` light, `k` heavy, `w/s/a/d` direction, grounded or not) to a
   `MoveType` through `MOVE_BY_STATE`. A ground or air state sees a non-`NONE` move and hands it to
   `AttackState.give_move`, which builds a `MoveManager` for `player.move_for(move_type)` (the held
   weapon's table).
2. Each frame `AttackState` calls `MoveManager.do_move`, which advances the current `Power` (startup,
   attack, recovery; charge and chained powers pick the next power index) and a `Cast` inside it.
3. During attack frames `Power` places each `Hitbox` in world space, tests it against the opponent's
   hurtbox (`CapsuleCollider.intersects`) and checks `opponent.is_vulnerable()`.
4. On a hit, knockback = `fixed_force + variable_force * (d / 70 + d^2 / 12000)` with `d` the target's damage
   plus the cast's, along the hit angle mirrored by facing. `Player.apply_damage` adds damage (capped at 700),
   stores the knockback velocity, queues the stun and credits the attacker's `damage_done`.
5. The stun takes effect when the victim's current state next runs `physics_process`.
6. `FrameChangeApplier` applies the move's per-frame velocity and position data to caster and victims.

### Weapons

- `WeaponSpawner` (two, one per side) waits a randomised cooldown, takes a random spear or hammer from the
  `WeaponPool`, and opens pickup after its spawn effect plays. A spawner does not respawn while more than
  two spawners exist (`is_crowded`).
- Pickup (`h`): each step, for every spawner and every player not in `AttackState`, `try_pick_up` requires a
  weapon on the stage, the player holding no weapon, the key, and overlap with the pickup capsule. It calls
  `Player.equip`, emits `weapon_equip`, hides the effect and returns the weapon to the pool.
- Drop (`h`, just pressed, holding a weapon, not attacking): the controller calls `Player.drop_weapon`,
  appends a `DroppedWeaponSpawner` for that weapon type, locks that player's pickup for 15 frames and
  emits `weapon_drop`. A dropped weapon despawns after 250 frames and the controller prunes the spawner.
  Its pickup effect (`SpawnerVFX`) is in the scene only while the spawner is active.
- The `weapon_type` and `spawner_N` observation sections report the held weapon and the spawners' weapons.

## Training runtime

`train(agent, make_reward_manager, checkpoints, opponent_cfg, ...)` builds a vectorised env, then calls
`TrainableAgent.learn`.

- **Envs and collection modes.** `num_envs` copies of `SelfPlayWarehouseBrawl`; `choose_collection` picks one
  of three modes and logs it. `IN_PROCESS` (one env, `DummyVecEnv`, SB3's own loop). `IN_WORKERS` (default for
  several envs when `unsupported_in_workers` finds nothing against the model: on-policy, SB3's own
  `collect_rollouts`, a plain `RolloutBuffer`, no gSDE; i.e. PPO and A2C): every rollout the trainer sends the
  weights (numpy `state_dict`, once per rollout) to each `RolloutWorkers` process, each `RolloutEnv` plays
  `n_steps // num_envs` frames locally with its own CPU copy of the policy (built once from a `PolicyBlueprint`:
  policy class, spaces, `policy_kwargs`, cloudpickled), and returns one `Trajectory`; `fill_buffer` puts them
  into SB3's `RolloutBuffer` with `add` and `compute_returns_and_advantage`, and `model.train()` updates as
  usual, workers idle meanwhile. `PER_FRAME` (recurrent policies, gSDE, off-policy, or forced): workers are a
  plain `Workers` (`SubprocVecEnv`) and the trainer's model predicts every frame's actions as one batch.
- **Exactness of `IN_WORKERS`.** `RolloutEnv.collect_rollout` mirrors `OnPolicyAlgorithm.collect_rollouts`:
  actions are sampled with the policy in evaluation mode, clipped for the env but stored raw, a truncated
  episode adds `gamma * V(terminal observation)` to the reward, episodes auto-reset and continue across rollouts
  (`episode_start` flags), and `last_value`/`last_done` feed the GAE. `tests/training/test_rollout_worker.py`
  checks the resulting buffer against SB3's own collection; the per-frame action, value and log-probability come
  from `LeanActor` when the policy is a plain Gaussian one (same sample, no SB3 call overhead). `learn_in_workers` mirrors
  `OnPolicyAlgorithm.learn` (`_setup_learn`, progress, `_dump_logs`, `train`). After a rollout `num_timesteps`
  advances frame by frame and `callback.on_step()` is called for each frame, so `SaveHandler` saves at the same
  counts as before (with the weights the rollout was played with); callbacks needing per-frame `locals` are
  not supported in this mode.
- **What crosses the process boundary.** An `EnvFactory` (reward-manager factory, `OpponentsCfg`,
  resolution), cloudpickled by SB3. Each worker builds its own env, reward manager (they hold per-episode
  state) and opponents; observations, rewards and infos come back. Workers start with "spawn": a fresh
  interpreter inherits no torch threads or pygame/SDL state (fork is unsafe with either on macOS) and the
  same code path works on Linux, macOS and Windows. Both modes share `WorkerEnvFactory`: a worker ignores
  SIGINT (the trainer saves and closes it), reseeds `random` (the engine draws from it) and torch (every
  fresh interpreter would otherwise sample the same actions), and limits torch to one thread (policies
  predict one observation at a time on the CPU).
- **Self-play.** `SelfPlayOpponent` reads its `CheckpointDirectory` from disk on every episode reset, so a
  worker sees checkpoints the trainer saved after the worker started. Saves are atomic (write, then
  rename); a checkpoint rotated away or unreadable between listing and loading falls back to an idle agent.
- **Device.** `resolve_device` picks the learner's device (explicit value, else CUDA, MPS, CPU); the
  trainer sets it on the agent. `TrainableAgent.device` defaults to the CPU, which is what opponents and
  match agents use. Observations leave `SelfPlayWarehouseBrawl` as float32 because MPS rejects float64.
- **Rollout size.** `SB3Agent`'s `n_steps` is the rollout of one update across all envs; each env runs
  `n_steps // num_envs` steps. `batch_size` is unchanged.
- **Changing `num_envs` or device.** SB3 sizes the rollout buffer from the env a model was built with and
  refuses `set_env` with another env count, so `learn` reloads the model through `BaseAlgorithm.load(env=...)`
  (a saved copy in memory). `num_timesteps` carries over. A checkpoint from one env resumes with eight.
- **Logging and shutdown.** `<start time>.monitor.csv` per run (`plot_results` merges all `*monitor.csv`
  files): `VecMonitor` per frame, and in `IN_WORKERS` the trainer writes the episodes workers report
  (`ResultsWriter`, also feeding SB3's `ep_rew_mean`); a resumed run starts a new file. `Workers.close`
  signals every worker and terminates stragglers, also after a crashed worker; `train` calls it on normal
  end, on an exception and on Ctrl-C (which also saves). `RolloutWorkers` receives with liveness polling and
  a 30 min cap: a dead or silent worker raises `WorkerError` naming it (a per-frame worker death surfaces as
  `EOFError`).

## Design patterns in use

| Pattern | Where |
| --- | --- |
| State | `PlayerObjectState` and its subclasses; the machine lives in `Player.physics_process` |
| Factory / registry | `PlayerStates.create`; `load_attack_tables`; `WeaponPool.get_weapon`; `PickupSpawner` subclasses built by `build_arena` and `WeaponSpawnController` |
| Observer | `Signal`; `RewardManager.subscribe_signals` connects reward handlers |
| Strategy | `Opponent` implementations in `OpponentsCfg`; `RewardTerm.func`; `ObsSection.read`; `MatchPlayer` callables injected into the pipelines |
| Object pool | `WeaponPool` recycles `Weapon` objects |
| Template method | `Agent` (`get_env_info` calls `_initialize`); `TrainableAgent._initialize` calls `_download_model`, `_load_model`, `_new_model`; `PickupSpawner` abstract hooks |
| Protocol-based dependency injection | `Combatant`, `AgentSignal`, `AgentEnv`, `CheckpointAgentFactory`, `CameraEnv`, `Drawable`, `PlayerView`, `Fighter` |

## Observation and action contracts

Observation: a flat float vector of 64 values, `player_*` sections (the observing agent) then `opponent_*`
sections, each block 32 values built from `PLAYER_SECTIONS` in `ai2/game/observation.py`. Sections are
addressed by name with `env.obs_helper.get_section(obs, "player_pos")`. Bounds are as declared and some
do not match the values (positions and velocities are in game units, not [-1, 1]); they are kept so existing
agents keep working.

| Section | Size | Value |
| --- | --- | --- |
| `pos` | 2 | x, y, clamped to [-18, 18] and [-7, 7] |
| `vel` | 2 | x, y, clamped to [-10, 10] |
| `facing` | 1 | 1 right, 0 left |
| `grounded`, `aerial` | 1 each | on a surface; the inverse |
| `jumps_left` | 1 | 0 to 2 |
| `state` | 1 | state `observation_index` (0 to 12) |
| `recoveries_left` | 1 | 0 to 1 |
| `dodge_timer` | 1 | frames left in the dodge |
| `stun_frames` | 1 | frames left in the stun |
| `damage` | 1 | damage / 700 |
| `stocks` | 1 | lives left (start at 3) |
| `move_type` | 1 | `MoveType` value of the current move, 0 if none |
| `weapon_type` | 1 | 0 punch, 1 spear, 2 hammer |
| `spawner_1` to `spawner_4` | 3 each | x, y, code (0 none, 1 random, 2 spear, 3 hammer); zeros if absent |
| `moving_platform_pos`, `moving_platform_vel` | 2 each | platform position and velocity |

Action: a vector of 10 values in [0, 1]; a value above `PRESS_THRESHOLD` (0.5) is a pressed key. Order is
the member order of `Key` in `ai2/game/core/keys.py`.

| Index | Key | Use |
| --- | --- | --- |
| 0, 1, 2, 3 | `W`, `A`, `S`, `D` | up (neutral move direction), left, down (fast fall, down moves), right |
| 4 | `space` | jump |
| 5 | `h` | pick up or drop a weapon |
| 6 | `l` | dodge, dash, backdash |
| 7 | `j` | light attack |
| 8 | `k` | heavy attack |
| 9 | `g` | taunt |

`env.act_helper.press_keys(["a", "j"])` builds an action by key name.

## Public API

These names are re-exported through each package's `__all__` and are what participant code and the
backend rely on.

| Package | Exports |
| --- | --- |
| `ai2.game` | `WarehouseBrawl`, `FPS`, `Key`, `PRESS_THRESHOLD`, `ActHelper`, `ObsHelper`, `Signal`, `SignalName`, `AgentLabel`, `Facing`, `MoveType`, `WeaponType`, `Result`, `MatchStats`, `PlayerStats`, `CameraResolution`, `RESOLUTION_SIZES`, `Camera`, `SOUNDTRACK_PATH`, `GameObject`, `Player`, `PlayerInputHandler`, `KeyStatus`, and every state class (`AttackState`, `StunState`, `KOState`, ...) with `PlayerObjectState` |
| `ai2.agents` | `Agent`, `AgentEnv`, `TrainableAgent`, `SB3Agent`, `CustomAgent`, `RecurrentPPOAgent`, `MLPPolicy`, `MLPExtractor`, `ConstantAgent`, `RandomAgent`, `BasedAgent`, `ClockworkAgent`, `UserInputAgent`, `resolve_model_path`, `download_drive_model`, `ModelNotFoundError`, `resolve_device` |
| `ai2.training` | `train`, `TrainLogging`, `CollectionMode`, `WorkerError`, `plot_results`, `SelfPlayWarehouseBrawl`, `RewardManager`, `RewardTerm`, `SignalSubscription`, `RewardMode`, the reward functions, `OpponentsCfg`, `Opponent`, `AgentOpponent`, `WeightedOpponent`, `SelfPlayOpponent`, `SelfPlayLatest`, `SelfPlayRandom`, `CheckpointAgentFactory`, `CheckpointDirectory`, `CheckpointMode`, `SaveHandler` |
| `ai2.match` | `run_match`, `run_real_time_match`, `match_result`, `VideoRecorder` |
| `ai2.tournament` | `load_agent_class`, `load_submission`, `GuardedAgent`, `ValidationPipeline`, `ValidationResult`, `BattlePipeline`, `BattleResult`, `MatchSpec`, `MatchPlayer`, `play_match`, `Tournament`, `Match`, `elo_update`, `expected_score`, `DEFAULT_RATING`, `BATTLE_SECONDS`, `VALIDATION_SECONDS`, `Side`, `TournamentError`, `AgentLoadError`, `AgentFailureError`, `BracketError`, `InvalidWinnerError` |

The submission contract: a file defining `SubmittedAgent`, a subclass of `Agent`, constructible with no
arguments. `load_submission(path, side)` imports it under a module name unique to the file, constructs
it, points a `TrainableAgent`'s `model_dir` at the file's folder, and wraps it in a `GuardedAgent`.
`GuardedAgent` turns any exception (including `SystemExit`) or an action with the wrong shape or
non-finite values into `AgentFailureError(side, ...)`, which a caller can score as a forfeit. Pipelines
take a `MatchPlayer` callable, so a backend or a test can replace the engine.

## Assets

`ai2/game/assets/`, resolved by `ai2.game.assets`:

| Folder | Content |
| --- | --- |
| `moves/{unarmed,spear,hammer}` | 11 move JSON files per weapon, named `<Weapon> <MoveName>.json` |
| `sprites/player/{movement,taunt}`, `sprites/attacks` | body and attack animations (GIF, some PNG), keyed by file stem |
| `vfx/{spawner,spear,hammer}` | spawn, idle, pickup and despawn effects |
| `map`, `ui`, `weapons` | stage, platform and background images; scoreboard icons; held-weapon images |
| `audio` | `soundtrack.mp3`, played by the real-time match |

`docs/aisquaredv4.gif` is the README demo and `docs/banner.svg` is the README banner.

## Testing

`tests/` mirrors the packages; all tests run headless (`tests/conftest.py` sets the SDL dummy drivers).

| Directory | Covers |
| --- | --- |
| `tests/golden` | replay of recorded matches |
| `tests/game` | action layout, capsule overlap, move JSON parsing, observation layout, key input, state transitions, weapon drop and pickup |
| `tests/agents` | agent contract, scripted agents, model path resolution, trainable agents, device resolution, the `user/my_agent.py` template |
| `tests/training` | env, reward manager and functions, opponents, checkpoints, worker processes, rollouts collected in workers (buffer against SB3's own collection, bootstrap, weight transport, mode choice), `train` (including parallel, resumed and interrupted runs), golden rewards |
| `tests/match` | runner determinism and result, video writing, real-time loop |
| `tests/tournament` | loader, guard and pipelines with submission fixtures, bracket against reference sequences, Elo, CLI |

Golden master: `tests/golden/fixtures` holds trajectories recorded from the original 2025 engine (six
seeds driven by `ScriptedFighter`, plus the stats of a `BasedAgent` versus `ClockworkAgent` match).
`test_trajectories.py` replays the recorded actions and compares every observation, environment reward,
termination flag and signal event. Further tests check that rendered frames have the right shape and
are reproducible and that rendering does not change the simulation. `test_runner.py` replays the recorded
`BasedAgent` versus `ClockworkAgent` stats, and `tests/training/test_golden_rewards.py` replays the
recorded reward-manager output. Re-record only for an intended mechanics change:
`uv run python -m tests.golden.record`.

## Dependencies

| Dependency | Imported by |
| --- | --- |
| `pygame==2.6.1` | rendering, `Scene`, game objects, `UserInputAgent`, real-time match |
| `pymunk==6.2.1` | physics bodies and shapes in `game` |
| `gymnasium==1.0.0` | observation/action `Box` spaces, `SelfPlayWarehouseBrawl`, agent typing |
| `numpy==2.1.1` | vectors across all packages |
| `pillow` | GIF decoding in `rendering.animation` |
| `stable-baselines3==2.5.0` | `SB3Agent`, `TrainableAgent`, `CheckpointDirectory`, `SaveHandler`, `vec_env`, `train` |
| `sb3-contrib==2.5.0` | `RecurrentPPOAgent` |
| `torch==2.4.1` | `MLPPolicy`, `MLPExtractor` |
| `imageio[ffmpeg]` | `VideoRecorder` |
| `matplotlib` | `plot_results` |
| `gdown` | `download_drive_model` |

Python is pinned to 3.12 (`.python-version`; `requires-python >=3.12,<3.13`). The previous 3.10 pin existed
only for the removed Tenstorrent `ttnn` package, and 3.10 is end-of-life. `torch==2.4.1` has no 3.13
wheels and Stable-Baselines3 2.5 supports up to 3.12. uv manages the environment from `pyproject.toml`
and `uv.lock`. Dev tools: ruff, mypy, pytest. `.github/workflows/ci.yaml` runs ruff, format check, mypy and
pytest; it does not deploy or submit anything.

## Known quirks

These are inherited behaviours kept on purpose because the golden tests and trained agents depend on them.

- **Win signal names the winner.** In `WarehouseBrawl._apply_action`, when a player's stocks are at 0 or
  below the episode terminates and `SignalName.WIN` is emitted with the opponent's label, i.e. the player
  who still has stocks. The other signals label the affected or acting player (`SignalName.KNOCKOUT` and
  `SignalName.HIT_DURING_STUN`: the one knocked out or hit; drop and equip: the one who did it). If both players are
  at 0 stocks the signal fires twice, once per label. `on_win_reward` therefore returns +1 for `PLAYER`.
- **Checkpoint cadence.** `SaveHandler` saves whenever the model's `num_timesteps` enters a new multiple of
  `save_freq` (the model's own count, which continues across resumed runs), and once more when training
  ends or is interrupted. The count advances by `num_envs` per vector step, so a multiple may be stepped
  over; the file is named by the count actually reached.
- **Loose observation bounds.** Some `low`/`high` bounds in `PLAYER_SECTIONS` do not match the values
  (see Observation and action contracts).
