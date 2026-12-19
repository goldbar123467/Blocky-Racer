# GPU-Resident Isometric Bloxy Racing RL Platform — Technical Spec & Build Plan

**Primary Dev Box:** Windows 11 Pro + Ubuntu 24.04.4 LTS (WSL2, 8 GB RAM / 4 GB swap) · Ryzen 5 7600X · RTX 5070 12 GB (driver `617.42`) + Radeon iGPU · 1080p 239 Hz display  
**Scale-Up / Tournament Box:** NVIDIA GB10 (20 ARM cores, 121 GB unified memory, 56 GB free of 75 GB disk)  
**Delivery Mode:** Localhost browser application (`http://localhost:8000`, or SSH-tunneled from GB10) backed by a 100% GPU-resident CUDA simulation and training engine  
**Design Philosophy:** PufferLib-style systems engineering (static contiguous VRAM, Struct-of-Arrays buffers, CUDA Graphs, zero CPU-GPU observation copies) paired with a decoupled Casino/Broadcast viewing experience and real data-science telemetry underneath.

## 1. Compute Topology & Role Assignment

Your hardware splits cleanly into a **high-bandwidth local drafting + 239 Hz broadcast workstation** and a **high-memory unified-RAM tournament/sweep engine**:

| Machine | Specs | Role in This Project | Key Constraints & Optimizations |
| --- | --- | --- | --- |
| **Windows 11 + WSL2 (RTX 5070)** | Ryzen 5 7600X (6c/12t), RTX 5070 12 GB (`sm_120`, ~672 GB/s) + Radeon iGPU, 8 GB WSL2 RAM cap, 213 GB free on `C:` | **Drafting, kernel iteration, single-policy high-FPS training, & 239 Hz Casino Browser UI** | Keep all rollout buffers in 12 GB VRAM (not 8 GB WSL2 RAM); set `MAX_JOBS=2` for `nvcc`; route browser WebGL to Radeon iGPU |
| **NVIDIA GB10** | 20 ARM64 cores, **121 GB unified memory** (`sm_121`), 56 GB free of 75 GB disk | **Multi-policy "Stable" tournaments (16–64 rival CNNs), Protein hyperparameter sweeps, & `N = 8,192–16,384` env runs** | Compile natively on `aarch64` (`sm_121`); keep checkpoints/Parquet pruned to stay well under 56 GB free; tunnel `localhost:8000` over SSH to your Windows browser |
| **Google Cloud VM** | 4 vCPU, 31 GB RAM, no GPU, Debian 13 | **Not used for this project** (no GPU; free-trial credit expires ~Jan 20, 2027) | Avoid placing any project state or data on this VM |

### Dual-GPU & WSL2 Guardrails (RTX 5070 Box)

1. **Isolate the Browser onto the Radeon iGPU:** In Windows 11 (*Settings → System → Display → Graphics*), assign Chrome/Edge (or whichever browser runs the Three.js Casino UI) to the **AMD Radeon iGPU**. This leaves the RTX 5070 100% dedicated to CUDA inside WSL2 with zero display-compositor interference on your 239 Hz monitor.
2. **Never Install a Linux NVIDIA Driver Inside WSL2:** Your Windows host driver (`617.42`) already exposes the RTX 5070 to WSL2. Inside Ubuntu WSL2, install **only** the `cuda-toolkit` package (for `nvcc` and headers) so it links cleanly against `/usr/lib/wsl/lib/libcuda.so`.
3. **Respect the 8 GB WSL2 RAM Limit:**
   - Cap parallel CUDA C++ builds with `MAX_JOBS=2` (or `3`) in `Makefile`—running `ninja` across all 12 threads during `nvcc` compiles will OOM an 8 GB WSL2 VM.
   - Keep DuckDB constrained with `SET memory_limit='1GB';` and flush Parquet batches directly to disk.
   - Never allocate gigabytes of pinned CPU RAM; keep rollout tensors strictly in the RTX 5070's 12 GB VRAM.
4. **Stay on Native WSL2 ext4 Storage:** Clone and build inside `~/projects/bloxy-cuda-racer` (ext4), never `/mnt/c/`, to avoid 9P filesystem overhead. Keep an eye on `C:` disk usage (213 GB free) by compressing Parquet logs (`ZSTD`) and retaining only top-K checkpoints.

## 2. High-Level Architecture

The platform runs as two decoupled layers so training never waits on rendering:

| Layer | Responsibility | Where It Runs |
| --- | --- | --- |
| **Trainer & Sim Engine (`engine/`)** | GPU procedural track generator, batched drift physics, fused isometric CNN rasterizer, static-buffer PPO + CUDA Graphs, async DuckDB/Parquet logger, FastAPI WebSocket broadcaster | WSL2 RTX 5070 (drafting) **or** NVIDIA GB10 (tournaments / sweeps) |
| **Broadcast Viewer (`web/`)** | Three.js / WebGL2 3D isometric bloxy renderer, Casino HUD (seed roulette, live moneyline odds, ghost replay), and toggleable "Pit Wall" data-science drawer | Windows 11 browser at `http://localhost:8000` (on Radeon iGPU; connects directly to WSL2 or via `ssh -L 8000:localhost:8000 <gb10>`) |

### Data Flow (Single-Step Lifecycle)

1. **GPU Step Kernel:** Advances `N = 2,048` cars (RTX 5070) or `N = 8,192–16,384` cars (GB10) in parallel using flat Struct-of-Arrays (SoA) state tensors in GPU memory.
2. **GPU Rasterizer Kernel:** Projects an egocentric isometric bloxy patch around each car directly into a pre-allocated `(N, 4, 64, 64)` `uint8` GPU tensor.
3. **CUDA-Graphed Policy Pass:** CNN encoder + recurrent/MLP core evaluates actions and critic values $V(s_t)$ in `BF16` directly from that GPU pointer.
4. **Async Broadcast Tap (Non-Blocking):** Every `16 ms` (60 Hz), a tiny async copy grabs only the **8–16 featured cars' state structs** (~1.2 KB) plus aggregate training KPIs and pushes a binary WebSocket frame to `localhost:8000`.
5. **Async Telemetry Flush:** Completed episodes (seed ID, lap time, sector splits, crash count, policy ID) and PPO update metrics flush asynchronously to ZSTD-compressed Parquet / DuckDB.

## 3. Repository & Directory Structure

```text
~/projects/bloxy-cuda-racer/
├── SPEC.md                     # This specification & build plan
├── pyproject.toml              # Python 3.12 dependencies (managed with uv 0.11.32)
├── Makefile                    # Auto-detects sm_120 (5070) vs sm_121 (GB10); sets MAX_JOBS=2 on WSL2
├── engine/
│   ├── cuda/
│   │   ├── track_gen.cu        # Deterministic Philox PRNG procedural bloxy track generator
│   │   ├── physics.cu          # Batched arcade drift physics & checkpoint logic
│   │   ├── iso_raster.cu       # Fused egocentric 64x64 isometric pixel rasterizer
│   │   └── binding.cpp         # Zero-copy PyTorch C++ / CUDA op bindings
│   ├── env_gpu.py              # Puffer-style static GPU buffer wrapper (SoA tensors)
│   ├── policy.py               # Impala-ResNet / Nature CNN + optional MinGRU + Actor-Critic
│   ├── ppo_trainer.py          # Single-file static-buffer PPO with BF16 & CUDA Graphs
│   ├── odds_engine.py          # TrueSkill/Elo tracker + live V(s_t) moneyline odds calculator
│   ├── telemetry.py            # Async DuckDB (1 GB cap) + ZSTD Parquet logger
│   └── server.py               # FastAPI + WebSocket binary broadcaster & seed control API
├── web/
│   ├── index.html
│   ├── package.json            # Vite + TypeScript + Three.js (Node 22.23.2 / npm 10.9.8)
│   └── src/
│       ├── main.ts             # WebSocket client & smooth 60–239 Hz interpolation loop
│       ├── isoScene.ts         # InstancedMesh 3D bloxy isometric track & car renderer (+ optional Blender 5.3 .glb cars)
│       ├── casinoHud.ts        # Seed Roulette, Moneyline Odds Ticker, Record Alerts
│       └── pitWallDrawer.ts    # Toggleable real data-science charts (loss, KL, Pareto)
└── data/
    ├── checkpoints/            # Top-K pruned policy weights ("Stable" roster)
    └── telemetry.duckdb        # Persistent run history, seed records, & Elo ratings
```

*Path to PufferLib 5.0 Native CUDA C:* Because `track_gen.cu`, `physics.cu`, and `iso_raster.cu` operate on flat contiguous arrays, you can draft rapidly in PyTorch on your RTX 5070 and later port those exact `.cu` kernels into PufferLib 5.0's `ocean/your_env/` native CUDA C backend with minimal rewrite.

## 4. GPU Simulation & Procedural Seed Engine

### 4.1 Deterministic Track Seed Generator (`track_gen.cu`)

- **Grid Dimensions:** `64 × 64` voxel/tile footprint per track (expandable to `128 × 128`), stored as `uint8` tile IDs + `uint8` heightmap (`8 KB` per track).
- **Seed Partitioning (Preventing Memorization):**
  - **Training Pool:** Seeds `0 .. 999,999` (randomly sampled per env reset or curriculum-weighted).
  - **Championship Validation Pool (Held-Out):** Seeds `1,000,000 .. 1,000,999` (never trained on; used for live casino showdowns and generalization scoring).
- **Tile Vocabulary:** `0 = Void/Grass`, `1 = Asphalt`, `2 = Curb (high-grip apex)`, `3 = Wall/Barrier`, `4 = Boost Pad`, `5 = Checkpoint Gate`, `6 = Start/Finish Line`.
- **Track Metadata (Auto-Computed per Seed):** Track length, total curvature (radians), hairpin count, boost count, and a 1–5 star **Track Difficulty Rating** displayed on the casino race card.

### 4.2 Batched Arcade Drift Physics (`physics.cu`)

- **Parallelism:** 1 CUDA thread per environment (`N = 2,048` default on RTX 5070; `N = 8,192–16,384` on GB10).
- **State Struct-of-Arrays (FP32):** `pos_x, pos_y, vel_x, vel_y, heading, ang_vel, drift_charge, checkpoint_idx, step_count, best_lap_ms`.
- **Physics Model:** 2D arcade-kart / drift bicycle model with lateral tire friction vs. drift slip state, boost-pad velocity impulse, elastic-damped wall scrape (speed penalty without instant-death frustration), and automatic stuck-agent respawn after 300 steps without checkpoint progress.
- **Staggered Initialization:** Environments initialize with staggered step offsets so episode resets never synchronize into a single-frame spike.

### 4.3 Fused Egocentric Isometric CNN Rasterizer (`iso_raster.cu`)

- **Output Tensor:** `(N_envs, 4, 64, 64)` in `uint8`, pre-allocated once in GPU memory.
  - **Channels 0–2 (RGB):** Crisp isometric bloxy projection centered on the car, rendered from a tile-sprite lookup table in CUDA constant/shared memory.
  - **Channel 3 (Auxiliary Tactical Mask):** Encodes local elevation, next-checkpoint directional gradient, and boost/curb highlights so the CNN converges faster without inflating channel count.
- **Zero-Copy Handover:** Exposed directly as a PyTorch CUDA tensor view (`torch::from_blob`) into the CNN forward pass.

## 5. Deep Learning & Puffer-Style PPO Specification

### 5.1 Action Space & Observation Fusion

- **Actions (9-Action Discrete Combo):** `{Steer: Left / Straight / Right} × {Throttle / Coast / Drift-Brake}`. Discrete action combos converge faster and more cleanly than raw continuous actions in arcade drift racing.
- **Auxiliary Vector Input (6 floats):** Normalized speed, lateral slip velocity, angular velocity, drift charge, relative angle to next checkpoint, and distance to next checkpoint—concatenated with the flattened CNN embedding before the actor/critic heads.

### 5.2 Network Architecture (`policy.py`)

- **Visual Backbone:** 3-layer Nature CNN (`32 → 64 → 64`) for maximum FPS during Phase 3 drafting, upgrading to a lightweight **Impala-style ResNet** (`16 → 32 → 32` residual stacks) for multi-seed generalization.
- **Temporal Core (Phase 5 Upgrade):** **MinGRU** (parallelizable linear recurrence, matching PufferLib 5.0's PufferNet) + Highway/residual connections to capture drift momentum and blind corners without LSTM bottlenecks.
- **Precision:** `BF16` mixed precision on Blackwell 5th-gen Tensor Cores (`sm_120` & `sm_121`), with FP32 master weights and AdamW.

### 5.3 Reward Shaping (Time-Optimization Objective)

| Signal | Trigger | Purpose |
| --- | --- | --- |
| **Dense Progress** | $+\Delta d_{\text{checkpoint}}$ along track centerline | Guides early exploration without local minima |
| **Time Penalty** | Small negative constant per step ($-c_{\text{step}}$) | Forces strict lap-time minimization |
| **Apex & Boost Bonus** | Passing through curb/boost tiles while maintaining forward velocity | Encourages fast racing lines over cautious wall-hugging |
| **Wall Scrape Penalty** | Proportional to impact speed against tile ID `3` | Discourages wall-riding exploits |
| **Lap Completion Bonus** | Large sparse bonus scaled inversely with lap time | Directly aligns policy gradient with record-breaking runs |

### 5.4 Memory Budgets: RTX 5070 (12 GB) vs. NVIDIA GB10 (121 GB)

| Component | RTX 5070 Draft Config (`N = 2,048`, `T = 64`, 1 Policy) | GB10 Tournament Config (`N = 16,384`, `T = 64`, 16-Policy Stable) |
| --- | --- | --- |
| Rollout Observation Buffer (`4×64×64 uint8`) | **2.15 GB** | **17.18 GB** |
| Rollout Scalars & Env State SoA | **0.09 GB** | **0.72 GB** |
| Policy Weights, Gradients, Adam States, BF16 Activations | **1.60 GB** | **~24.0 GB** (16 concurrent policies) |
| CUDA Graph Workspace & Allocator Headroom | **0.90 GB** | **~4.0 GB** |
| **Total GPU Memory Footprint** | **~4.74 GB / 12 GB** (~7.26 GB free) | **~45.9 GB / 121 GB** (~75 GB free) |
| **Host WSL2 RAM Footprint** | **< 2.0 GB / 8 GB** (DuckDB capped at 1 GB) | Unified with above |

## 6. Localhost Casino Broadcast UI & Data Science Engine

### 6.1 Binary WebSocket Protocol (`ws://localhost:8000/ws/race`)

- **Frame Rate:** 60 Hz push from `server.py` (browser interpolates car transforms smoothly at up to 239 Hz on your display).
- **Track Load Event (JSON, on seed change):** Sends the `64 × 64` tile ID + heightmap array once (~8 KB) plus track handicap metadata.
- **Per-Tick Race Frame (Binary ArrayBuffer, ~1.2 KB/frame = ~72 KB/s):**
  - Header: `step_count`, `global_sps`, `gpu_util_pct`, `seed_id`, `record_lap_ms`.
  - Featured Cars (8–16 slots): `policy_id, x, y, heading, speed, drift_state, lap_ms, live_value_est, win_prob`.
- **Control REST Endpoints:** `POST /api/seed/spin` (new random seed), `POST /api/seed/{id}` (load exact seed), `POST /api/mode` (switch between *Live Training Table*, *Championship Validation Showdown*, or *Ghost Record Replay*).
- **Optional Blender 5.3 Asset Pipeline:** Since Blender 5.3 is installed on Windows, you can export lightweight low-poly bloxy `.glb` kart models into `web/public/models/` for the Three.js broadcast view while keeping the CUDA training rasterizer 100% procedural.

### 6.2 Casino / Entertainment Layer vs. Underlying Data Science

| Casino / Broadcast Feature (Front-of-House) | Real Data Science Mechanism (Back-of-House) |
| --- | --- |
| **Seed Roulette & Handicap Card** | Deterministic PRNG seed sampling + automated geometric complexity extraction + Train vs. Held-Out Validation split |
| **Live Moneyline Odds Ticker (`-180`, `+240`)** | Real-time win probability fusing Critic value estimate $V(s_t)$, current sector split delta, and persistent **TrueSkill / Elo** rating across seeds |
| **Stable Roster ("Horses" Competing Head-to-Head)** | Multi-checkpoint / multi-hyperparameter evaluation running simultaneously (draft 4 horses on 5070; scale to 16–64 horses on GB10) |
| **Record Alert & Ghost Car Replay** | Automatic action-sequence snapshotting whenever any background env beats the seed's Personal Best (PB) lap time |
| **Toggleable "Pit Wall" Drawer** | Live DuckDB/Parquet queries rendering PPO policy loss, value loss, KL divergence, clip fraction, entropy, explained variance, and **Lap Time vs. Crash Rate Pareto frontier** |

## 7. Workstation Readiness Checklist (Already Installed vs. To Install)

**Already ready inside Ubuntu 24.04.4 WSL2:**
- `Python 3.12.3`, `uv 0.11.32`, `Node 22.23.2`, `npm 10.9.8`, `git 2.43.0`, `gh 2.96.0`, RTX 5070 visible via Windows driver `617.42`.

**Remaining setup before Phase 0:**
1. **WSL2 CUDA Toolkit (No Driver):** Install `cuda-toolkit-12-8` (or `13-x`) inside Ubuntu WSL2 via NVIDIA's `wsl-ubuntu` apt repo. Verify `nvidia-smi` and `nvcc --version`.
2. **Windows Browser GPU Routing:** Assign your browser executable to the AMD Radeon iGPU in Windows Graphics Settings so the RTX 5070 stays 100% free for CUDA.
3. **Python Project Env (`uv`):** Create `.venv` inside `~/projects/bloxy-cuda-racer` with PyTorch `cu128`/`cu130` wheels, `fastapi`, `uvicorn`, `duckdb`, `pyarrow`, and `ninja`.
4. **GB10 Sync (Before Phase 5):** Verify SSH key access (`ssh -L 8000:localhost:8000 <gb10>`) and confirm `nvcc` + ARM64 PyTorch CUDA wheels on the GB10.

## 8. Phased Build Plan & Exit Criteria

### Phase 0 — WSL2 Kernel Hello-World (Days 1–2, RTX 5070)
- Scaffold `~/projects/bloxy-cuda-racer`, `pyproject.toml`, and `Makefile` (`MAX_JOBS=2`, auto-detect `sm_120` / `sm_121`).
- Build a minimal PyTorch C++/CUDA extension (`binding.cpp` + dummy kernel).
- **Exit Criterion:** Compiles cleanly within the 8 GB WSL2 RAM cap (`< 15s`) and modifies a GPU `torch.Tensor` in place with zero CPU copy.

### Phase 1 — GPU Track Generator + Batched Physics (Days 3–5, RTX 5070)
- Implement `track_gen.cu` (deterministic closed-loop bloxy tracks from `uint64` seed) and `physics.cu` (arcade drift + checkpoints + auto-respawn).
- Run a headless benchmark stepping `2,048` and `4,096` environments with random actions.
- **Exit Criterion:** Physics throughput **> 1,000,000 env steps/sec** on the RTX 5070 with `< 5%` CPU usage and `< 1 GB` WSL2 RAM.

### Phase 2 — Fused Isometric CNN Rasterizer + Visual Sanity Check (Days 6–8, RTX 5070)
- Implement `iso_raster.cu` producing `(N, 4, 64, 64)` `uint8` isometric patches directly in VRAM.
- Dump 16 sample observations to PNGs to verify car centering, isometric alignment, curb/wall contrast, and checkpoint gradient channel.
- **Exit Criterion:** Combined `physics + iso_raster` throughput **> 250,000 env steps/sec** at `N = 2,048` with `VRAM < 1 GB`.

### Phase 3 — Puffer-Style Static-Buffer PPO + CUDA Graphs (Days 9–12, RTX 5070)
- Implement `policy.py` (Nature CNN → Impala-ResNet) and `ppo_trainer.py` with static GPU rollout buffers, `BF16` AMP, and `torch.compile(mode="reduce-overhead")` / CUDA Graph capture.
- Add async DuckDB (`memory_limit='1GB'`) + ZSTD Parquet telemetry (`telemetry.py`).
- **Exit Criterion:** Agent completes clean laps and drops lap time measurably on a fixed seed; RTX 5070 GPU utilization **> 90%** in `nvidia-smi dmon`, VRAM **< 5.5 GB**, WSL2 RAM **< 3 GB**.

### Phase 4 — Localhost Casino Broadcast UI (Days 13–17, Windows Browser + WSL2)
- Build `server.py` (FastAPI + 60 Hz binary WebSocket tap) and `web/` (Three.js `InstancedMesh` isometric bloxy world, interpolated cleanly for 239 Hz).
- Implement Seed Roulette, Track Handicap card, Ghost Car replay, and live Moneyline Odds ticker (`odds_engine.py`).
- **Exit Criterion:** Smooth browser rendering on the Radeon iGPU while background RTX 5070 training throughput drops by **< 5%**.

### Phase 5 — GB10 Scale-Up, Multi-Seed Stable & Pit Wall (Days 18–22, NVIDIA GB10 + Windows Browser)
- Pull repo onto the NVIDIA GB10, compile for `sm_121` (`aarch64`), and launch a 16-policy Stable sweep across the procedural Training Pool with live evaluation on held-out Championship seeds.
- Tunnel `localhost:8000` over SSH to your Windows browser and wire up the toggleable **Pit Wall** data-science drawer (KL, entropy, generalization gap, Pareto frontier).
- **Exit Criterion:** Agents generalize to unseen Championship seeds on first sight, live odds track true win probabilities, and total disk footprint on GB10 stays comfortably under 10 GB.
