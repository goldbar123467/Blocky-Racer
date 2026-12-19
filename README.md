# Blocky Racer

A kart-racing reinforcement-learning platform that lives on the GPU: procedurally
generated circuits, drift physics and an isometric rasterizer run as CUDA kernels, PPO
trains on their output without a copy, and a browser shows the result as a race broadcast
with live odds.

The full design is in [SPEC.md](SPEC.md). Phases 0 to 4 are built; Phase 5 (scale-up on the
GB10) is not.

## Run it

Needs an NVIDIA GPU with the CUDA 13 toolkit, `uv`, and Node 22 for the web view.

```bash
make                                             # build build/libbloxy.so
uv run pytest                                    # all tests
uv run python -m engine.ppo_trainer --minutes 15 # train on 256 generated tracks
cd web && npm install && npm run build && cd ..  # build the browser view once
uv run python -m engine.server                   # http://localhost:8000
```

Training and the race server are separate processes. The trainer writes checkpoints to
`data/checkpoints/`, telemetry to `data/parquet/`, and a status file; the server picks up
new checkpoints at the start of each race. Either can run without the other.

## What is in the box

| Part | Where | Notes |
| --- | --- | --- |
| Physics | `engine/cuda/physics.cu` | One kernel thread per kart. Drift with a three-tier boost, walls, curbs, grass, boost pads, coins, shortcuts, checkpoints, laps. |
| Rasterizer | `engine/cuda/iso_raster.cu` | `(N, 4, 64, 64)` uint8 observations, drawn straight into the PPO rollout buffer. |
| Tracks | `engine/trackgen.py` | Seed to 96x96 tile map. Two generator families scored against 233 real kart and race circuits (`tools/track_score.py`). Built on the CPU and uploaded as a bank. |
| Environment | `engine/env.py` | `RacerEnv`: reset, step, render on tensors PyTorch already owns. |
| Policy | `engine/policy.py` | Nature CNN or Impala ResNet, six side inputs, actor and critic heads, BF16 autocast. |
| Trainer | `engine/ppo_trainer.py` | Static GPU buffers (2048 envs x 64 steps), GAE, clipped PPO, AdamW, `torch.compile`. |
| Telemetry | `engine/telemetry.py` | Background thread writes ZSTD Parquet; DuckDB (1 GB cap) reads it. |
| Race server | `engine/server.py` | Runs an 8-kart race at 30 ticks/s and streams it as binary WebSocket frames. |
| Odds | `engine/odds_engine.py` | Elo between races; live win probability from rating, gap and the critic's value. |
| Browser | `web/` | Vite, TypeScript, Three.js. Two looks of the same race: voxel broadcast and hologram tactical. |
| Art | `art/` | Blender look-dev scenes the web view mirrors; reference renders in `art/renders/`. |

## The browser view

- **Timing tower** with gap, moneyline odds and points for each kart. Click a row to
  follow that kart.
- **Track handicap card**: seed, difficulty (1 to 5), map, lap length, hairpins,
  shortcuts, coins, boost pads, track record.
- **Seed Roulette** (`S`): spin to a new track. `POST /api/seed/{id}` picks one.
- **Three tables**: Live table (eight karts on the newest policy), Championship (saved
  policies head to head on held-out seeds 1,000,000 to 1,000,999, rated by Elo) and
  Ghost replay (the record lap).
- **Two looks** (`V`): Broadcast (voxel island) and Tactical (hologram). **Camera**
  (`C`): follow or whole circuit; the mouse wheel zooms.
- **Pit wall** (`P`): training curves from the Parquet store.

Points per kart: lap 100, clean lap +40, shortcut +50, drift boost +20, boost pad +15,
coin +10, wall hit -5.

## Wire format

`ws://localhost:8000/ws/race` sends JSON for events and bytes for race frames.

- `{"type": "track", ...}`: tiles, heights, centreline, shortcuts, coins, metadata, the
  colour palette and the kart roster. Sent on connect and when the seed changes.
- `{"type": "record", ...}` and `{"type": "results", ...}`.
- Race frame, little endian, one per tick: a 36-byte header (`magic u16, version u8,
  n_karts u8, tick u32, seed u32, global_sps f32, gpu_util f32, record_lap_ms u32,
  race_time_ms u32, state u8, mode u8, race_laps u8, has_ghost u8, steps_millions f32`)
  then 48 bytes per kart (`roster u16, lap u8, flags u8, x f32, y f32, heading f32,
  speed f32, drift f32, lap_ms u32, best_ms u32, value f32, win_prob f32, progress f32,
  points u16, place u8, coins u8`). `engine/server.py` and `web/src/protocol.ts` hold the
  two ends; a test keeps them in step.

## Measured on the dev box (RTX 5070, WSL2, 2026-12-19)

| What | Result | Spec target |
| --- | --- | --- |
| Physics alone, 2048 envs, random actions in the kernel | 350 to 520 M env steps/s | > 1 M |
| Physics + rasterizer, 2048 envs | 3.5 to 5.0 M env steps/s | > 250 k |
| PPO training, 2048 envs x 64 steps, action repeat 2 | 380 to 390 k steps/s | |
| GPU busy while training (`nvidia-smi dmon`, 1 s samples) | 96% mean, 98% of seconds at 90% or more | > 90% |
| VRAM while training | 4.5 GB in tensors, 5.4 GB reserved by PyTorch | < 5.5 GB |
| Trainer RAM (peak RSS) | 2.8 GB | < 3 GB |
| One fixed track, 120 updates (31 M steps, 85 s) | mean lap 35.8 s to 22.7 s, 6 clean laps per episode | laps complete, lap time drops |
| 256 tracks, 14 minutes (309 M steps) | mean lap speed 8.8 to 12.3 tiles/s | |
| Training slowdown from the race server | about 1% | |
| Training slowdown with the browser open on the same PC | 8 to 9% at 30 fps, 10 to 12% at 60 fps | < 5% (not met) |

The last row was measured with headless Chrome at 1600x900 against alternating
training-alone windows. The browser held its frame rate with no slow frames, so rendering
is smooth; it is the trainer that pays. The cost does not come from the stream (a
Windows-side reader that draws nothing costs 1.4%), from CPU load (0.2%), or from sharing
the RTX: with Chrome forced onto the integrated Radeon it was still 7 to 8.5%. A blank page
costs 2%. So on this PC any browser that is drawing the scene slows CUDA in WSL by
about 6%, whichever GPU draws it. While training is live the page draws at 30 fps, the
stream's own rate (`?fps=60` overrides). Watching from another device avoids the cost.

## Where it differs from the spec

- The tile map is 96x96 with a 4-tile road, not 64x64: generated tracks then score 58
  against real circuits instead of 43.
- Track generation runs in NumPy on the CPU and is uploaded as a bank of tracks; there
  is no `track_gen.cu`.
- Shortcuts and coins were added (tile ids 7 and 8).
- Each kart is its own environment, so karts do not collide with each other and there
  is no slipstream. In the broadcast they can overlap.
- The race stream is 30 Hz (the physics tick); the browser interpolates to the display
  rate.
- Records, ghosts and ratings are kept in `data/telemetry.duckdb`; training telemetry is
  Parquet only.

## Data and licences

`data/real_tracks/` holds centrelines derived from OpenStreetMap (ODbL), the TUM
racetrack database (LGPL-3.0) and bacinger/f1-circuits (MIT). See
[data/real_tracks/SOURCES.md](data/real_tracks/SOURCES.md).
