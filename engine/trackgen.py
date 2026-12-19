"""The project's track generator: seed -> centreline -> playable track.

    track = make_track(seed)                 # full track: tiles, gates, boosts, coins, shortcuts
    cl = generate(seed).cl                   # centreline only (what tools.trackgen_eval scores)

Two layout families are mixed by seed, because they fail in opposite ways and together
cover far more of what real circuits look like than either alone:

  skeleton  a region grown on a coarse lattice, then rounded: tightly folded kart-style
            layouts with hairpin fingers and parallel legs (where shortcuts appear)
  chain     a chain of straights and eased corners sampled from real-track statistics
            and closed by a solve: flowing road-circuit layouts with long straights

Both were developed against the real-track scorer (docs/real_track_stats.md).
"""

from __future__ import annotations

import math

import numpy as np

from engine import trackgen_chain, trackgen_skeleton
from engine.track_build import Track, build_track
from engine.track_ref import philox4x32

GRID = 96
HALF_WIDTH = 2.0
SKELETON_SHARE = 0.65
MIN_LAP_W = 45.0  # shortest lap worth racing, in road widths
MAX_REDRAWS = 4
WALL_MARGIN = 1.25 + 0.6  # wall band plus slack between the road edge and the map edge


def family(seed: int) -> str:
    u = philox4x32((seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, 0x46414D, 0), (0x424C4F58, 0x59))[0] / 2**32
    return "skeleton" if u < SKELETON_SHARE else "chain"


class Layout:
    def __init__(self, cl, grid, half_width, family, angle):
        self.cl, self.grid, self.half_width, self.family, self.angle = cl, grid, half_width, family, angle


def _lap_widths(cl: np.ndarray, half_width: float) -> float:
    return float(np.linalg.norm(np.roll(cl, -1, axis=0) - cl, axis=1).sum()) / (2.0 * half_width)


def _turned(cl: np.ndarray, grid: int, half_width: float, seed: int) -> tuple[np.ndarray, float]:
    """Turn the layout by a random angle about its middle, if it still fits the map.

    The skeleton family is built on an axis-aligned lattice; without this its straights
    all run along the grid. Turning changes nothing about the lap itself.
    """
    margin = half_width + WALL_MARGIN
    mid = 0.5 * (cl.min(0) + cl.max(0))
    rng = np.random.Generator(np.random.Philox(key=[seed & 0xFFFFFFFFFFFFFFFF, 0x7475726E]))
    for ang in rng.uniform(-math.pi, math.pi, size=10):
        c, s = math.cos(ang), math.sin(ang)
        q = (cl - mid) @ np.array([[c, s], [-s, c]])
        lo, hi = q.min(0), q.max(0)
        if (hi - lo).max() <= grid - 2 * margin:
            return q - 0.5 * (lo + hi) + grid / 2, float(ang)
    return cl, 0.0


def generate(seed: int, grid: int = GRID, half_width: float = HALF_WIDTH) -> Layout:
    """Closed centreline for this seed (an object with .cl, .grid, .half_width)."""
    fam = family(seed)
    cl = None
    if fam == "chain":
        # The chain family sometimes falls back to a small fat loop: redraw those.
        for k in range(MAX_REDRAWS):
            c = np.asarray(trackgen_chain.generate((seed + k * 0x9E3779B97F4A7C15) % 2**63, grid=grid, half_width=half_width).cl, dtype=np.float64)
            if _lap_widths(c, half_width) >= MIN_LAP_W:
                cl = c
                break
        else:
            fam = "skeleton"
    if cl is None:
        cl = np.asarray(trackgen_skeleton.generate(seed, grid=grid, half_width=half_width).cl, dtype=np.float64)
    angle = 0.0
    if fam == "skeleton":
        cl, angle = _turned(cl, grid, half_width, seed)
    return Layout(cl, grid, half_width, fam, angle)


def make_track(seed: int, grid: int = GRID, half_width: float = HALF_WIDTH) -> Track:
    """The full playable track for a seed."""
    lay = generate(seed, grid, half_width)
    t = build_track(lay.cl, grid, half_width, seed)
    t.info["family"] = lay.family
    return t


def main(argv=None) -> None:
    """uv run python -m engine.trackgen OUT_DIR [seed ...]: write track_<seed>.json and sheet.png."""
    import sys
    from pathlib import Path

    from PIL import Image

    from engine.track_build import preview

    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0] if args else "out/tracks")
    seeds = [int(a) for a in args[1:]] or list(range(12))
    out.mkdir(parents=True, exist_ok=True)
    tracks = [make_track(s) for s in seeds]
    for t in tracks:
        (out / f"track_{t.seed}.json").write_text(t.to_json())
        print(t.info["family"], t.meta())
    cols = min(6, len(tracks))
    rows = [np.concatenate([preview(t, 4) for t in tracks[r:r + cols]] + [np.zeros_like(preview(tracks[0], 4))] * (cols - len(tracks[r:r + cols])), axis=1)
            for r in range(0, len(tracks), cols)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(out / "sheet.png")


if __name__ == "__main__":
    main()
