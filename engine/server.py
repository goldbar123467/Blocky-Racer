"""Race server: runs a featured race on the GPU and broadcasts it to the browser.

    uv run python -m engine.server            # http://localhost:8000

Decoupled from training: the trainer is a separate process that writes checkpoints,
Parquet telemetry and data/status.json. This process reads those, runs one small race
(8 karts, one track) with the roster's policies at real time, and pushes it over
`/ws/race`:

  JSON  {"type": "track", ...}    once per track: tiles, heights, centreline, meta, roster
  JSON  {"type": "results"|"record", ...}
  bytes race frame                 every physics tick (30 Hz); layout in pack_frame()

REST: POST /api/seed/spin, POST /api/seed/{id}, POST /api/mode, GET /api/state,
GET /api/pitwall. The built web app (web/dist) is served at /.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import math
import random
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from engine import odds_engine
from engine.env import RacerEnv, TrackBank
from engine.policy import load_policy
from engine.track_ref import CHAMPIONSHIP_SEEDS, TRAIN_SEEDS
from engine.trackgen import make_track

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
N_KARTS = 8
RACE_DISTANCE = 900.0   # tiles: a race is 2 to 4 laps, whichever comes closest to this
TICK = 1.0 / 30.0
COUNTDOWN_S, RESULTS_S, FINISH_GRACE_S = 3.0, 7.0, 12.0
BURST_TICKS = 15         # the race is simulated half a second at a time (see RaceRoom._burst)
MODES = ("live", "championship", "ghost")
STATE_GRID, STATE_RACING, STATE_FINISHED, STATE_REPLAY = range(4)
FRAME_MAGIC, FRAME_VERSION = 0xB10C, 1
HEADER = struct.Struct("<HBBIIffIIBBBBf")          # 36 bytes
KART = struct.Struct("<HBBfffffIIfffHBB")          # 48 bytes
POINTS = dict(lap=100, clean=40, shortcut=50, drift=20, boost=15, coin=10, wall=-5)


def _palette() -> dict:
    spec = importlib.util.spec_from_file_location("bloxy_palette", ROOT / "art" / "blender" / "palette.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(styles=mod.STYLES, kart=mod.KART,
                liveries=[dict(name=n, body=b, stripe=s) for n, b, s in mod.LIVERIES],
                liveries_glow=[dict(name=n, body=b, stripe=s) for n, b, s in mod.LIVERIES_GLOW])


class Store:
    """Seed records (with the ghost lap) and Elo ratings, in data/telemetry.duckdb."""

    def __init__(self, path: Path = DATA / "telemetry.duckdb"):
        import duckdb

        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self.con.execute("SET memory_limit='1GB'")
        self.con.execute("CREATE TABLE IF NOT EXISTS records (seed BIGINT PRIMARY KEY, lap_ms INTEGER, policy VARCHAR, "
                         "kart VARCHAR, ts DOUBLE, ghost BLOB)")
        self.con.execute("CREATE TABLE IF NOT EXISTS elo (policy VARCHAR PRIMARY KEY, rating DOUBLE, races INTEGER)")
        self.con.execute("CREATE TABLE IF NOT EXISTS races (ts DOUBLE, seed BIGINT, mode VARCHAR, result VARCHAR)")
        self.lock = threading.Lock()

    def record(self, seed: int):
        with self.lock:
            row = self.con.execute("SELECT lap_ms, policy, kart, ghost FROM records WHERE seed = ?", [seed]).fetchone()
        if not row:
            return None
        return dict(lap_ms=row[0], policy=row[1], kart=row[2], ghost=np.frombuffer(row[3], dtype=np.float32).reshape(-1, 3))

    def set_record(self, seed: int, lap_ms: int, policy: str, kart: str, ghost: np.ndarray) -> None:
        with self.lock:
            self.con.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?, ?, ?)",
                             [seed, lap_ms, policy, kart, time.time(), ghost.astype(np.float32).tobytes()])

    def record_seeds(self) -> list[int]:
        with self.lock:
            return [r[0] for r in self.con.execute("SELECT seed FROM records ORDER BY ts DESC").fetchall()]

    def ratings(self) -> dict[str, float]:
        with self.lock:
            return dict(self.con.execute("SELECT policy, rating FROM elo").fetchall())

    def save_race(self, seed: int, mode: str, order: list[dict], ratings: dict[str, float]) -> None:
        with self.lock:
            self.con.execute("INSERT INTO races VALUES (?, ?, ?, ?)", [time.time(), seed, mode, json.dumps(order)])
            for policy, rating in ratings.items():
                self.con.execute("INSERT INTO elo VALUES (?, ?, 1) ON CONFLICT (policy) DO UPDATE SET rating = ?, races = elo.races + 1",
                                 [policy, rating, rating])


class Roster:
    """The policies ("horses") available to race: roster snapshots plus the live one."""

    def __init__(self):
        self.entries: list[dict] = []
        self._loaded: dict[str, tuple[float, object, dict]] = {}

    def refresh(self) -> None:
        paths = sorted((DATA / "checkpoints").glob("*.pt"))
        entries = []
        for p in paths:
            try:
                mtime = p.stat().st_mtime
                if p.name not in self._loaded or self._loaded[p.name][0] != mtime:
                    policy, meta = load_policy(p)
                    self._loaded[p.name] = (mtime, policy, meta)
                _, policy, meta = self._loaded[p.name]
            except Exception:  # noqa: BLE001 - a half-written or foreign file is skipped
                continue
            pid = "live" if p.stem == "latest" else p.stem
            entries.append(dict(id=pid, policy=policy, update=int(meta.get("update", 0)), run=meta.get("run", ""),
                                repeat=int(meta.get("repeat", 2)), lap_speed=float(meta.get("lap_speed", float("nan")))))
        entries.sort(key=lambda e: (e["id"] != "live", -e["update"]))
        self.entries = entries

    def lineup(self, mode: str) -> list[dict]:
        """One entry per kart. Live table: the newest policy on every kart. Championship:
        up to 8 different snapshots head to head."""
        if not self.entries:
            return []
        if mode == "live":
            return [self.entries[0]] * N_KARTS
        distinct = self.entries[:N_KARTS]
        return [distinct[i % len(distinct)] for i in range(N_KARTS)]


class RaceRoom:
    def __init__(self):
        self.palette = _palette()
        self.store = Store()
        self.roster = Roster()
        self.mode = "live"
        self.pending_seed: int | None = None
        self.track_msg = "{}"
        self.track_version = 0
        self.frame = b""
        self.frame_id = 0
        self.events: list[tuple[int, str]] = []
        self.event_id = 0
        self.trainer_status: dict = {}
        self.gpu_util = 0.0
        self.lock = threading.Lock()
        self.stop = False
        self.rng = random.Random()
        self.seed = 0
        self.laps = 3
        self.viewer: dict = {}
        self.last_error = ""

    # ---- control ---------------------------------------------------------------------------
    def request_seed(self, seed: int | None) -> None:
        self.pending_seed = -1 if seed is None else int(seed)

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.pending_seed = -1

    def _event(self, payload: dict) -> None:
        with self.lock:
            self.event_id += 1
            self.events = self.events[-20:] + [(self.event_id, json.dumps(payload))]

    def _pick_seed(self) -> int:
        if self.pending_seed is not None and self.pending_seed >= 0:
            return self.pending_seed
        if self.mode == "championship":
            return self.rng.randint(*CHAMPIONSHIP_SEEDS)
        if self.mode == "ghost":
            seeds = self.store.record_seeds()
            if seeds:
                return self.rng.choice(seeds[:50])
        return self.rng.randint(*TRAIN_SEEDS)

    # ---- background helpers -------------------------------------------------------------------
    def _poll(self) -> None:
        while not self.stop:
            try:
                self.trainer_status = json.loads((DATA / "status.json").read_text())
            except Exception:  # noqa: BLE001
                pass
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.gpu_util = float(out.strip().splitlines()[0])
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2.0)

    # ---- one race --------------------------------------------------------------------------------
    def _load_track(self, seed: int):
        track = make_track(seed)
        self.seed = seed
        self.laps = max(2, min(4, round(RACE_DISTANCE / track.length)))
        bank = TrackBank.from_tracks([track])
        env = RacerEnv(bank, n=N_KARTS, seed=seed, random_start=False, max_steps=2**30, stuck_limit=2**30)
        env.reset(stagger=False)
        lineup = self.roster.lineup(self.mode)
        ratings = self.store.ratings()
        record = self.store.record(seed)
        # Start grid: two columns, four rows, behind the line.
        cl, m = track.cl, len(track.cl)
        ds = track.length / m
        grid = []
        for k in range(N_KARTS):
            back = 2.0 + 1.6 * (k // 2) + (0.8 if k % 2 else 0.0)
            idx = int(round(-back / ds)) % m
            p, q = cl[idx], cl[(idx + 1) % m]
            t = (q - p) / np.linalg.norm(q - p)
            lateral = (0.85 if k % 2 == 0 else -0.85) * min(1.0, track.half_width / 2.0)
            grid.append((p[0] - t[1] * lateral, p[1] + t[0] * lateral, math.atan2(t[1], t[0]), idx, back))
        g = torch.tensor(grid, dtype=torch.float32, device="cuda")
        env.f("pos_x").copy_(g[:, 0]); env.f("pos_y").copy_(g[:, 1]); env.f("heading").copy_(g[:, 2])
        env.i("cl_idx").copy_(g[:, 3].int())
        env.f("track_s").copy_(g[:, 3] * ds)
        env.f("lap_prog").copy_(-g[:, 4])
        meta = track.meta()
        meta.update(family=track.info.get("family", ""), mode=self.mode, laps=self.laps,
                    record_ms=record["lap_ms"] if record else 0, record_kart=record["kart"] if record else "")
        msg = json.loads(track.to_json())
        msg.update(type="track", meta=meta, palette=self.palette, points=POINTS,
                   karts=[dict(slot=k, name=self.palette["liveries"][k]["name"],
                               policy=(lineup[k]["id"] if lineup else "untrained"),
                               update=(lineup[k]["update"] if lineup else 0),
                               elo=round(ratings.get(lineup[k]["id"], odds_engine.ELO_START)) if lineup else 1500)
                          for k in range(N_KARTS)])
        with self.lock:
            self.track_msg = json.dumps(msg)
            self.track_version += 1
        return track, env, lineup, ratings, record

    def _act(self, env: RacerEnv, lineup: list[dict], values: torch.Tensor) -> torch.Tensor:
        obs = env.render()
        actions = torch.zeros(N_KARTS, dtype=torch.int64, device="cuda")
        if not lineup:
            actions.random_(0, 9)
            return actions
        by_policy: dict[str, list[int]] = {}
        for k, e in enumerate(lineup):
            by_policy.setdefault(e["id"], []).append(k)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for pid, ks in by_policy.items():
                idx = torch.tensor(ks, device="cuda")
                logits, value = lineup[ks[0]]["policy"](obs[idx], env.aux[idx])
                # Sampled at half temperature: steadier than the training policy, but
                # karts sharing a policy still drive their own race.
                g = -torch.log(-torch.log(torch.rand_like(logits).clamp_(1e-9, 1.0)))
                actions[idx] = (logits * 2.0 + g).argmax(dim=1)
                values[idx] = value
        return actions

    def _burst(self, env: RacerEnv, lineup: list[dict], repeat: int, race_tick: int, hold: dict) -> list:
        """Simulate BURST_TICKS ticks without leaving the GPU and read them back together.

        The trainer owns the GPU; every time this process touches it the driver has to
        switch contexts, and doing that 30 times a second cost training several percent.
        Simulating half a second ahead and streaming the ticks from memory needs two
        visits a second instead. The broadcast runs half a second behind the simulation."""
        bf = torch.empty((BURST_TICKS, *env.sf.shape), device="cuda")
        bi = torch.empty((BURST_TICKS, *env.si.shape), dtype=torch.int32, device="cuda")
        bv = torch.empty((BURST_TICKS, N_KARTS), device="cuda")
        for b in range(BURST_TICKS):
            if (race_tick + b) % repeat == 0:
                hold["actions"] = self._act(env, lineup, hold["values"])
            env.step(hold["actions"])
            bf[b].copy_(env.sf)
            bi[b].copy_(env.si)
            bv[b].copy_(hold["values"])
        f, i, v = bf.cpu().numpy(), bi.cpu().numpy(), bv.cpu().tolist()
        return [(f[b], i[b], v[b]) for b in range(BURST_TICKS)]

    def _race(self) -> None:
        self.roster.refresh()
        seed = self._pick_seed()
        self.pending_seed = None
        track, env, lineup, ratings, record = self._load_track(seed)
        m, length, ds = len(track.cl), track.length, track.length / len(track.cl)
        repeat = lineup[0]["repeat"] if lineup else 2
        replay_only = self.mode == "ghost" and record is not None
        kart_names = [l["name"] for l in self.palette["liveries"]]
        policy_ids = [e["id"] for e in lineup] if lineup else ["untrained"] * N_KARTS
        elo = [ratings.get(p, odds_engine.ELO_START) for p in policy_ids]
        hold = dict(values=torch.zeros(N_KARTS, device="cuda"), actions=torch.zeros(N_KARTS, dtype=torch.int64, device="cuda"))
        ahead: list = []                       # ticks already simulated, waiting to be shown
        sf, si, vals = env.sf.cpu().numpy(), env.si.cpu().numpy(), [0.0] * N_KARTS
        trails: list[list[tuple[float, float, float]]] = [[] for _ in range(N_KARTS)]
        prev_laps = [0] * N_KARTS
        finish_ms: list[int | None] = [None] * N_KARTS
        still = [0] * N_KARTS
        last_prog = [-1e9] * N_KARTS
        record_ms = record["lap_ms"] if record else 0
        ghost = record["ghost"] if record else None
        state, tick, race_tick, t_state = STATE_REPLAY if replay_only else STATE_GRID, 0, 0, time.perf_counter()
        first_finish_tick = None
        next_t = time.perf_counter()
        probs = [1.0 / N_KARTS] * N_KARTS
        while not self.stop:
            if self.pending_seed is not None:
                return
            now = time.perf_counter()
            if state == STATE_GRID and now - t_state >= COUNTDOWN_S:
                state, t_state = STATE_RACING, now
            if state in (STATE_RACING, STATE_FINISHED) and not replay_only:
                if not ahead:
                    ahead = self._burst(env, lineup, repeat, race_tick, hold)
                sf, si, vals = ahead.pop(0)
                race_tick += 1
            F, I = env.sf_names.index, env.si_names.index
            laps = si[I("lap_count")]
            prog = [float(laps[k] * length + sf[F("lap_prog")][k]) for k in range(N_KARTS)]
            # Rescue a kart that has made no progress for five seconds.
            for k in range(N_KARTS):
                if state != STATE_RACING or finish_ms[k] is not None:
                    continue
                still[k] = still[k] + 1 if prog[k] < last_prog[k] + 0.02 else 0
                last_prog[k] = max(last_prog[k], prog[k])
                if still[k] > 150:
                    j = int(si[I("cl_idx")][k])
                    p, q = track.cl[j], track.cl[(j + 1) % m]
                    env.f("pos_x")[k], env.f("pos_y")[k] = float(p[0]), float(p[1])
                    env.f("heading")[k] = math.atan2(q[1] - p[1], q[0] - p[0])
                    env.f("vel_x")[k] = 0.0; env.f("vel_y")[k] = 0.0
                    still[k] = 0
            # Lap events: records, ghost capture, finishers.
            for k in range(N_KARTS):
                if state == STATE_RACING or state == STATE_FINISHED:
                    trails[k].append((float(sf[F("pos_x")][k]), float(sf[F("pos_y")][k]), float(sf[F("heading")][k])))
                if laps[k] > prev_laps[k]:
                    lap_ms = int(si[I("last_lap_ms")][k])
                    if (record_ms == 0 or lap_ms < record_ms) and lineup:
                        record_ms = lap_ms
                        ghost = np.array(trails[k], dtype=np.float32)
                        self.store.set_record(seed, lap_ms, policy_ids[k], kart_names[k], ghost)
                        self._event(dict(type="record", seed=seed, lap_ms=lap_ms, kart=k, name=kart_names[k]))
                    trails[k] = []
                    prev_laps[k] = int(laps[k])
                    if laps[k] >= self.laps and finish_ms[k] is None:
                        finish_ms[k] = int(race_tick * TICK * 1000)
                        if first_finish_tick is None:
                            first_finish_tick = race_tick
                            state = STATE_FINISHED
            if state in (STATE_RACING, STATE_FINISHED):
                pace = max(float(np.hypot(sf[F("vel_x")], sf[F("vel_y")]).mean()), 6.0)
                probs = odds_engine.win_probabilities(elo, prog, vals, self.laps * length, pace)
                if any(f is not None for f in finish_ms):
                    winner = min((f, k) for k, f in enumerate(finish_ms) if f is not None)[1]
                    probs = [1.0 if k == winner else 0.0 for k in range(N_KARTS)]
            order = sorted(range(N_KARTS), key=lambda k: (finish_ms[k] if finish_ms[k] is not None else 10**9, -prog[k]))
            place = {k: r for r, k in enumerate(order)}
            ghost_xyh = None
            if ghost is not None and len(ghost) and state in (STATE_RACING, STATE_FINISHED, STATE_REPLAY):
                ghost_xyh = ghost[(tick if replay_only else race_tick) % len(ghost)]
            self.frame = self._pack(state, tick, race_tick, record_ms, sf, si, env, policy_ids, vals, probs,
                                    prog, place, finish_ms, ghost_xyh, replay_only)
            self.frame_id += 1
            tick += 1
            # End of race: results, ratings, then the next race.
            all_done = all(f is not None for f in finish_ms)
            if state == STATE_FINISHED and (all_done or (race_tick - first_finish_tick) * TICK > FINISH_GRACE_S):
                result = [dict(place=r + 1, kart=k, name=kart_names[k], policy=policy_ids[k], finish_ms=finish_ms[k],
                               best_ms=int(si[I("best_lap_ms")][k]), points=self._points(si, I, k)) for r, k in enumerate(order)]
                new = odds_engine.update_ratings(ratings, [policy_ids[k] for k in order])
                changed = {p: r for p, r in new.items() if abs(r - ratings.get(p, odds_engine.ELO_START)) > 1e-9}
                self.store.save_race(seed, self.mode, result, changed)
                self._event(dict(type="results", seed=seed, result=result,
                                 ratings={p: round(r) for p, r in new.items()}))
                end = time.perf_counter() + RESULTS_S
                while time.perf_counter() < end and not self.stop and self.pending_seed is None:
                    time.sleep(0.05)
                return
            if replay_only and tick > max(len(ghost) * 2, 300):
                return
            next_t += TICK
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()

    @staticmethod
    def _points(si, I, k: int) -> int:
        pts = (POINTS["lap"] * si[I("lap_count")][k] + POINTS["clean"] * si[I("n_clean")][k]
               + POINTS["shortcut"] * si[I("n_shortcut")][k] + POINTS["drift"] * si[I("n_drift")][k]
               + POINTS["boost"] * si[I("n_boost")][k] + POINTS["coin"] * si[I("n_coin")][k]
               + POINTS["wall"] * si[I("n_wall")][k])
        return int(max(0, min(65535, pts)))

    def _pack(self, state, tick, race_tick, record_ms, sf, si, env, policy_ids, values, probs, prog, place, finish_ms,
              ghost_xyh, replay_only) -> bytes:
        """Frame layout (little endian).

        header, 36 bytes: magic u16, version u8, n_karts u8, tick u32, seed u32, global_sps f32,
          gpu_util f32, record_lap_ms u32, race_time_ms u32, state u8, mode u8, race_laps u8, has_ghost u8,
          total_steps_millions f32
        kart, 48 bytes each (n_karts, then one more if has_ghost): roster_index u16, lap u8, flags u8,
          x f32, y f32, heading f32, speed f32, drift_charge f32, lap_ms u32, best_ms u32, value f32,
          win_prob f32, race_progress f32, points u16, place u8, coins u8
          flags: 1 drifting, 2 on shortcut, 4 finished, 8 ghost, 16 boosting
        """
        F, I = env.sf_names.index, env.si_names.index
        st = self.trainer_status
        fresh = time.time() - st.get("time", 0) < 15
        ids = sorted(set(policy_ids))
        n = 0 if replay_only else N_KARTS
        out = [HEADER.pack(FRAME_MAGIC, FRAME_VERSION, n, tick & 0xFFFFFFFF, self.seed & 0xFFFFFFFF,
                           float(st.get("sps", 0.0)) if fresh else 0.0, self.gpu_util, record_ms,
                           int(race_tick * TICK * 1000), state, MODES.index(self.mode), self.laps,
                           1 if ghost_xyh is not None else 0, float(st.get("total_steps", 0)) / 1e6)]
        for k in range(n):
            speed = float(np.hypot(sf[F("vel_x")][k], sf[F("vel_y")][k]))
            flags = ((1 if sf[F("drift_charge")][k] > 0 else 0) | (2 if si[I("sc_side")][k] else 0)
                     | (4 if finish_ms[k] is not None else 0) | (16 if speed > env.params["vmax"] * 1.05 else 0))
            out.append(KART.pack(ids.index(policy_ids[k]), int(min(si[I("lap_count")][k], 255)), flags,
                                 sf[F("pos_x")][k], sf[F("pos_y")][k], sf[F("heading")][k], speed,
                                 sf[F("drift_charge")][k], int(si[I("lap_steps")][k] * TICK * 1000),
                                 int(si[I("best_lap_ms")][k]), values[k], probs[k], prog[k], self._points(si, I, k),
                                 place[k], int(min(si[I("n_coin")][k], 255))))
        if ghost_xyh is not None:
            out.append(KART.pack(0xFFFF, 0, 8, float(ghost_xyh[0]), float(ghost_xyh[1]), float(ghost_xyh[2]),
                                 0.0, 0.0, 0, record_ms, 0.0, 0.0, 0.0, 0, 255, 0))
        return b"".join(out)

    def run(self) -> None:
        threading.Thread(target=self._poll, name="poll", daemon=True).start()
        while not self.stop:
            try:
                self._race()
            except Exception as e:  # noqa: BLE001 - keep the broadcast alive; show the error in /api/state
                self.last_error = f"{type(e).__name__}: {e}"
                time.sleep(1.0)


# ---- pit wall queries --------------------------------------------------------------------------
_pit_cache: dict = {"t": 0.0, "data": None}
PIT_COLUMNS = ("update", "total_steps", "sps", "lap_time_s", "lap_speed", "ep_return", "ep_walls", "ep_clean_laps",
               "ep_laps", "policy_loss", "value_loss", "approx_kl", "clip_frac", "entropy", "explained_variance")


def pitwall() -> dict:
    """Training curves for the newest run and the lap-time / crash-rate points per update."""
    if time.time() - _pit_cache["t"] < 3.0 and _pit_cache["data"] is not None:
        return _pit_cache["data"]
    from engine.telemetry import connect

    con = connect()
    data: dict = dict(run=None, updates={}, pareto=[], runs=[])
    try:
        runs = con.execute("SELECT run, max(update), max(total_steps), max(ts) FROM updates WHERE run IS NOT NULL "
                           "GROUP BY run ORDER BY max(ts) DESC LIMIT 8").fetchall()
        data["runs"] = [dict(run=r[0], updates=r[1], steps=r[2]) for r in runs]
        if runs:
            run = runs[0][0]
            have = {r[0] for r in con.execute("DESCRIBE updates").fetchall()}
            cols = [c for c in PIT_COLUMNS if c in have]
            n = con.execute("SELECT count(*) FROM updates WHERE run = ?", [run]).fetchone()[0]
            every = max(1, n // 400)
            rows = con.execute(f"SELECT {', '.join(cols)} FROM updates WHERE run = ? AND update % ? = 0 ORDER BY update",
                               [run, every]).fetchall()
            data["run"] = run
            data["updates"] = {c: [None if (v is None or (isinstance(v, float) and v != v)) else v for v in col]
                               for c, col in zip(cols, zip(*rows))} if rows else {}
            # Pareto view: each point is a block of updates: mean lap time vs wall hits per lap.
            pts = con.execute(
                "SELECT (update / ?) AS block, avg(best_lap_s) FILTER (WHERE best_lap_s > 0), "
                "sum(n_wall) * 1.0 / nullif(sum(laps), 0), sum(laps) FROM episodes WHERE run = ? GROUP BY block "
                "HAVING sum(laps) >= 20 ORDER BY block", [max(1, n // 40), run]).fetchall()
            data["pareto"] = [dict(block=int(b), lap_s=l, walls_per_lap=w, laps=int(k)) for b, l, w, k in pts
                              if l is not None and w is not None]
    finally:
        con.close()
    _pit_cache.update(t=time.time(), data=data)
    return data


# ---- web app ---------------------------------------------------------------------------------------
class _Lazy:
    """The race room opens the database and loads CUDA, so it is created when the server
    starts, not when this module is imported."""

    _room: RaceRoom | None = None

    def __getattr__(self, name):
        if _Lazy._room is None:
            _Lazy._room = RaceRoom()
        return getattr(_Lazy._room, name)

    def __setattr__(self, name, value):
        setattr(_Lazy._room, name, value)


room = _Lazy()


@contextlib.asynccontextmanager
async def _lifespan(_app):
    threading.Thread(target=room.run, name="race", daemon=True).start()
    yield
    room.stop = True


app = FastAPI(title="Blocky Racer", lifespan=_lifespan)


@app.post("/api/seed/spin")
def seed_spin():
    room.request_seed(None)
    return {"ok": True}


@app.post("/api/seed/{seed}")
def seed_set(seed: int):
    if not (0 <= seed <= CHAMPIONSHIP_SEEDS[1]):
        raise HTTPException(400, "seed out of range")
    room.request_seed(seed)
    return {"ok": True, "seed": seed}


@app.post("/api/mode")
def mode_set(body: dict):
    mode = body.get("mode")
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    room.set_mode(mode)
    return {"ok": True, "mode": mode}


@app.get("/api/state")
def state():
    st = room.trainer_status
    return dict(mode=room.mode, seed=room.seed, gpu_util=room.gpu_util, error=room.last_error, viewer=room.viewer,
                roster=[dict(id=e["id"], update=e["update"], run=e["run"]) for e in room.roster.entries],
                ratings={p: round(r) for p, r in room.store.ratings().items()},
                trainer={k: st.get(k) for k in ("run", "update", "total_steps", "sps", "lap_time_s", "time")})


@app.get("/api/pitwall")
def api_pitwall():
    return JSONResponse(pitwall())


@app.post("/api/viewer")
def viewer(body: dict):
    """The page reports its own frame rate every two seconds."""
    room.viewer = dict(fps=float(body.get("fps", 0.0)), slow_frames=int(body.get("slow_frames", 0)),
                       look=str(body.get("look", ""))[:16], renderer=str(body.get("renderer", ""))[:120], time=time.time())
    return {"ok": True}


@app.get("/api/hold/{seconds}")
async def hold(seconds: float):
    """Answers after a delay. The page requests it when opened with ?hold=N, which delays
    its load event so a headless browser screenshots the race, not the empty first frame."""
    await asyncio.sleep(max(0.0, min(seconds, 150.0)))
    return Response(content=b"", media_type="text/plain")


@app.websocket("/ws/race")
async def ws_race(ws: WebSocket):
    await ws.accept()
    version, frame_id, event_id = -1, -1, room.event_id
    try:
        while True:
            if room.track_version != version:
                version = room.track_version
                await ws.send_text(room.track_msg)
            for eid, payload in list(room.events):
                if eid > event_id:
                    event_id = eid
                    await ws.send_text(payload)
            if room.frame_id != frame_id and room.frame:
                frame_id = room.frame_id
                await ws.send_bytes(room.frame)
            await asyncio.sleep(1.0 / 120.0)
    except (WebSocketDisconnect, RuntimeError):
        return


if (ROOT / "web" / "dist").exists():
    app.mount("/", StaticFiles(directory=ROOT / "web" / "dist", html=True), name="web")


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach it from other machines")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
