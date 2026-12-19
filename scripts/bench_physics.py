"""Phase 1 benchmark: physics throughput with random actions.

    uv run python scripts/bench_physics.py [--n 2048 4096] [--seconds 3] [--grid 64]

Two paths are timed for each N:
  kernel   random actions drawn inside the kernel, many physics steps per launch, and
           the CPU sleeps while it waits: the number for the SPEC's exit criterion
  api      one launch per step with actions made by torch.randint, the way training
           drives it (this one keeps a CPU core busy issuing launches)
  +raster  one physics step and one (n, 4, 64, 64) observation render per step: the
           number for the Phase 2 exit criterion
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from engine import native, track_ref  # noqa: E402
from engine.env import RacerEnv, TrackBank  # noqa: E402
from engine.track_build import build_track  # noqa: E402


def rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--tracks", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=500, help="physics steps per launch on the kernel path")
    a = ap.parse_args()

    tracks = [build_track(track_ref.generate(s).cl, 64, 2.6, s) for s in range(a.tracks)]
    bank = TrackBank.from_tracks(tracks)
    cores = os.cpu_count() or 1
    print(f"{native.build_info()} | {torch.cuda.get_device_name(0)} | {a.tracks} tracks | {cores} CPU threads")
    print(f"{'N':>6} {'path':>7} {'env steps/s':>14} {'CPU of 1 core':>14} {'CPU of all':>11} {'RSS MB':>8}")
    for n in a.n:
        env = RacerEnv(bank, n=n, seed=1)
        env.reset()
        env.step(None, repeat=50)
        native.wait()

        steps, t0, c0 = 0, time.perf_counter(), time.process_time()
        while time.perf_counter() - t0 < a.seconds:
            env.step(None, repeat=a.chunk)
            native.wait(500)
            steps += a.chunk
        native.sync()  # nothing may still be queued when the clock stops
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        print(f"{n:>6} {'kernel':>7} {n * steps / wall:>14,.0f} {cpu / wall:>13.1%} {cpu / wall / cores:>10.2%} {rss_mb():>8.0f}")

        steps, t0, c0 = 0, time.perf_counter(), time.process_time()
        while time.perf_counter() - t0 < a.seconds:
            for _ in range(200):
                env.step(torch.randint(0, 9, (n,), device="cuda"))
            native.sync()
            steps += 200
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        print(f"{n:>6} {'api':>7} {n * steps / wall:>14,.0f} {cpu / wall:>13.1%} {cpu / wall / cores:>10.2%} {rss_mb():>8.0f}")

        steps, t0, c0 = 0, time.perf_counter(), time.process_time()
        while time.perf_counter() - t0 < a.seconds:
            for _ in range(100):
                env.step(None)
                env.render()
            native.wait(100)
            steps += 100
        native.sync()
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        print(f"{n:>6} {'+raster':>7} {n * steps / wall:>14,.0f} {cpu / wall:>13.1%} {cpu / wall / cores:>10.2%} {rss_mb():>8.0f}"
              f"   VRAM held by torch {torch.cuda.memory_reserved() / 2**20:.0f} MB")

        laps = int(env.i("lap_count").sum())
        print(f"       sanity: {int(env.i('n_wall').sum())} wall hits, {laps} laps in progress, "
              f"mean speed {float(torch.hypot(env.f('vel_x'), env.f('vel_y')).mean()):.2f} tiles/s")


if __name__ == "__main__":
    main()
