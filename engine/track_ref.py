"""NumPy reference implementation of the procedural track generator.

This is the readable specification of what `engine/cuda/track_gen.cu` computes. It is
used to design the algorithm, to feed the Blender look-dev scene, and to cross-check
the CUDA kernel. One call builds one track from a uint64 seed, deterministically.

Geometry units are tiles. The grid is G x G tiles, tile (ix, iy) covers
[ix, ix+1) x [iy, iy+1), and arrays are indexed [iy, ix].
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

# ---- constants shared with the CUDA kernel -------------------------------------
G = 64  # grid size (tiles)
M = 128  # centerline points (equal arc length)
NCP = 16  # checkpoint gates (gate g sits at centerline point g * M / NCP)
F = 512  # fine samples of the raw curve
NH = 8  # radial harmonics
MAX_ATTEMPTS = 8

HALF_WIDTH = 2.6  # road half width
WALL_T = 1.5  # wall band thickness
RUNOFF_T = 2.0  # grass run-off width where a zone has one
FIT_HALF = 24.4  # half extent of the centerline bounding box after fitting
MAX_KAPPA = 1.0 / 3.1  # tightest allowed centerline radius is 3.1 tiles
MIN_CLEAR = 9.6  # min distance between far-apart centerline points
CLEAR_ARC = 12.0  # "far apart" means more than this much arc length away
HEIGHT_UNITS = 16  # uint8 height is in 1/16 tile

TILE_GRASS, TILE_ASPHALT, TILE_CURB, TILE_WALL, TILE_BOOST, TILE_GATE, TILE_START = range(7)

TRAIN_SEEDS = (0, 999_999)
CHAMPIONSHIP_SEEDS = (1_000_000, 1_000_999)

_MASK32 = 0xFFFFFFFF


# ---- Philox4x32-10 -------------------------------------------------------------
def philox4x32(ctr: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, int, int, int]:
    c0, c1, c2, c3 = ctr
    k0, k1 = key
    for r in range(10):
        if r:
            k0 = (k0 + 0x9E3779B9) & _MASK32
            k1 = (k1 + 0xBB67AE85) & _MASK32
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & _MASK32,
            p1 & _MASK32,
            ((p0 >> 32) ^ c3 ^ k1) & _MASK32,
            p0 & _MASK32,
        )
    return c0, c1, c2, c3


class TrackRng:
    """Counter-based draws: value i of attempt a of a seed is always the same."""

    STREAM = 0xB10C

    def __init__(self, seed: int):
        self.key = (seed & _MASK32, (seed >> 32) & _MASK32)

    def u(self, index: int, attempt: int = 0) -> np.float32:
        x = philox4x32((index, attempt, self.STREAM, 0), self.key)[0]
        return np.float32((x >> 8) * (1.0 / 16777216.0))


@dataclass
class Track:
    seed: int
    tiles: np.ndarray  # (G, G) uint8 tile ids
    height: np.ndarray  # (G, G) uint8, 1/16 tile
    seg: np.ndarray  # (G, G) uint8 nearest centerline point index
    cl: np.ndarray  # (M, 2) float32 centerline points
    kappa: np.ndarray  # (M,) float32 signed curvature
    length: float
    total_curvature: float
    hairpins: int
    boosts: int
    elevation: float
    difficulty: int
    attempt: int

    def meta(self) -> dict:
        return {
            "seed": self.seed,
            "length": round(self.length, 2),
            "total_curvature": round(self.total_curvature, 3),
            "hairpins": self.hairpins,
            "boosts": self.boosts,
            "elevation": round(self.elevation, 2),
            "difficulty": self.difficulty,
            "pool": "championship" if CHAMPIONSHIP_SEEDS[0] <= self.seed <= CHAMPIONSHIP_SEEDS[1] else "training",
        }

    def to_json(self) -> str:
        return json.dumps(
            {
                "meta": self.meta(),
                "grid": G,
                "tiles": self.tiles.flatten().tolist(),
                "height": self.height.flatten().tolist(),
                "seg": self.seg.flatten().tolist(),
                "kappa": np.round(self.kappa, 4).tolist(),
                "half_width": HALF_WIDTH,
                "height_units": HEIGHT_UNITS,
                "gates": NCP,
                "centerline": np.round(self.cl, 3).tolist(),
            }
        )


def _centerline(rng: TrackRng, attempt: int):
    """Raw closed curve -> fitted, arc-length resampled centerline for one attempt."""
    f32 = np.float32
    calm = f32(1.0 - 0.1 * attempt)
    wild = f32(0.30 + 0.34 * rng.u(0, attempt)) * calm
    amps = np.array([(0.3 + 0.7 * rng.u(1 + k, attempt)) * (k + 1) ** -0.75 for k in range(NH)], dtype=f32)
    amps[0] *= f32(0.5)  # k=1 only shifts the centre
    amps *= wild / amps.sum()
    phases = np.array([2 * math.pi * rng.u(9 + k, attempt) for k in range(NH)], dtype=f32)
    direction = f32(1.0) if rng.u(17, attempt) < 0.5 else f32(-1.0)
    squash = f32(0.68 + 0.32 * rng.u(18, attempt))
    rot = f32(2 * math.pi * rng.u(19, attempt))

    theta = (np.arange(F, dtype=f32) * f32(2 * math.pi / F)) * direction
    r = np.ones(F, dtype=f32)
    for k in range(NH):
        r += amps[k] * np.cos(f32(k + 1) * theta + phases[k])
    x = r * np.cos(theta)
    y = r * np.sin(theta) * squash

    # Smooth domain warp (gradient bounded below 1, so the loop cannot self-intersect).
    wx = np.zeros(F, dtype=f32)
    wy = np.zeros(F, dtype=f32)
    for j in range(2):
        lam = f32(1.1 + 1.3 * rng.u(20 + 4 * j, attempt))
        fa = f32(2 * math.pi * rng.u(21 + 4 * j, attempt))
        da = f32(2 * math.pi * rng.u(22 + 4 * j, attempt))
        ph = f32(2 * math.pi * rng.u(23 + 4 * j, attempt))
        amp = f32(0.34) * calm * lam / f32(2 * math.pi)
        arg = f32(2 * math.pi) / lam * (x * np.cos(fa) + y * np.sin(fa)) + ph
        wx += amp * np.cos(da) * np.sin(arg)
        wy += amp * np.sin(da) * np.sin(arg)
    x, y = x + wx, y + wy
    c, s = np.cos(rot), np.sin(rot)
    x, y = c * x - s * y, s * x + c * y

    # Fit the bounding box into the grid.
    cx, cy = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    ext = max(x.max() - x.min(), y.max() - y.min()) / 2
    scale = f32(FIT_HALF) / ext
    x = (x - cx) * scale + f32(G / 2)
    y = (y - cy) * scale + f32(G / 2)

    # Equal arc length resampling to M points.
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    seglen = np.sqrt(dx * dx + dy * dy)
    cum = np.concatenate([[0.0], np.cumsum(seglen, dtype=np.float64)])
    length = float(cum[-1])
    targets = np.arange(M) * (length / M)
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, F - 1)
    t = ((targets - cum[idx]) / np.maximum(seglen[idx], 1e-9)).astype(f32)
    px = x[idx] + t * dx[idx]
    py = y[idx] + t * dy[idx]
    return np.stack([px, py], axis=1).astype(f32), length


def _curvature(cl: np.ndarray, ds: float) -> np.ndarray:
    d = np.roll(cl, -1, axis=0) - cl
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = ang - np.roll(ang, 1)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    return (turn / ds).astype(np.float32)  # kappa[i] = turning at point i


def _valid(cl: np.ndarray, kappa: np.ndarray, ds: float) -> bool:
    k3 = (np.roll(kappa, 1) + kappa + np.roll(kappa, -1)) / 3
    if np.abs(k3).max() > MAX_KAPPA:
        return False
    gap = int(math.ceil(CLEAR_ARC / ds))
    i = np.arange(M)
    sep = np.abs(i[:, None] - i[None, :])
    sep = np.minimum(sep, M - sep)
    d = np.linalg.norm(cl[:, None, :] - cl[None, :, :], axis=2)
    return bool(d[sep > gap].min() >= MIN_CLEAR)


def _stars(length: float, total_curv: float, hairpins: int, kmax: float, elevation: float) -> int:
    score = 0.9 * (total_curv - 2 * math.pi) + 1.1 * hairpins + 6.0 * kmax + 0.6 * elevation + 0.004 * length
    for stars, thresh in ((5, 9.9), (4, 8.3), (3, 6.9), (2, 5.6)):
        if score >= thresh:
            return stars
    return 1


def generate(seed: int) -> Track:
    rng = TrackRng(seed)
    f32 = np.float32

    for attempt in range(MAX_ATTEMPTS):
        cl, length = _centerline(rng, attempt)
        ds = length / M
        kappa = _curvature(cl, ds)
        if _valid(cl, kappa, ds):
            break
    # If no attempt passed, the calmest (last) one is used as is.

    # Start/finish on the straightest stretch: rotate so that point 0 is the start.
    ak = np.abs(kappa)
    win = sum(np.roll(ak, -j) for j in range(-4, 7))
    start = int(np.argmin(win))
    cl = np.roll(cl, -start, axis=0)
    kappa = np.roll(kappa, -start)
    ak = np.abs(kappa)

    # Run-off zones (8 zones of 16 points) and boost strips.
    zone_runoff = np.array([rng.u(40 + z, attempt) < 0.35 for z in range(8)])
    n_boost_want = 1 + int(rng.u(50, attempt) * 3)
    boost_starts: list[int] = []
    gate_step = M // NCP
    for trial in range(12):
        if len(boost_starts) >= n_boost_want:
            break
        p = 6 + int(rng.u(51 + trial, attempt) * (M - 14))
        span = [(p + j) % M for j in range(-2, 6)]
        if ak[span].max() > 0.07:
            continue
        if any(abs(((p + j) % gate_step)) == 0 for j in range(0, 3)):
            continue
        if any(min(abs(p - q), M - abs(p - q)) < 10 for q in boost_starts):
            continue
        boost_starts.append(p)
    boost_seg = np.zeros(M, dtype=bool)
    for p in boost_starts:
        boost_seg[[(p + j) % M for j in range(3)]] = True

    # Terrain: three low-frequency waves, amplitude up to 1.5 tiles.
    elev = f32(1.5) * rng.u(60, attempt) ** 2
    yy, xx = np.meshgrid(np.arange(G, dtype=f32) + f32(0.5), np.arange(G, dtype=f32) + f32(0.5), indexing="ij")
    terr = np.zeros((G, G), dtype=f32)
    for j in range(3):
        lam = f32(26 + 30 * rng.u(61 + 3 * j, attempt))
        a = f32(2 * math.pi * rng.u(62 + 3 * j, attempt))
        ph = f32(2 * math.pi * rng.u(63 + 3 * j, attempt))
        terr += np.sin(f32(2 * math.pi) / lam * (xx * np.cos(a) + yy * np.sin(a)) + ph)
    terr = (terr / 3 + 1) / 2  # 0..1
    height = np.clip(np.rint(terr * elev * HEIGHT_UNITS), 0, 255).astype(np.uint8)

    # Per-tile nearest centerline segment (point i -> point i+1).
    a = cl[None, None, :, :]  # (1,1,M,2)
    b = np.roll(cl, -1, axis=0)[None, None, :, :]
    p = np.stack([xx, yy], axis=2)[:, :, None, :]  # (G,G,1,2)
    ab = b - a
    tt = np.clip(((p - a) * ab).sum(3) / np.maximum((ab * ab).sum(3), 1e-9), 0, 1)
    proj = a + tt[..., None] * ab
    dist = np.linalg.norm(p - proj, axis=3)  # (G,G,M)
    seg = dist.argmin(2)
    gi, gj = np.indices((G, G))
    d = dist[gi, gj, seg]
    t = tt[gi, gj, seg]
    abn = ab[0, 0][seg]
    rel = p[:, :, 0, :] - a[0, 0][seg]
    lat = abn[..., 0] * rel[..., 1] - abn[..., 1] * rel[..., 0]  # >0: left of travel
    along = seg + t  # in point units
    ds_tiles = length / M

    tiles = np.zeros((G, G), dtype=np.uint8)
    zone = seg // 16
    runoff = zone_runoff[zone]
    zone_pos = (along - zone * 16) * ds_tiles
    zone_len = 16 * ds_tiles
    near_zone_end = (zone_pos < WALL_T) | (zone_pos > zone_len - WALL_T)

    road = d < HALF_WIDTH
    wall_plain = (~road) & (d < HALF_WIDTH + WALL_T) & (~runoff | near_zone_end)
    grass_runoff = (~road) & runoff & ~near_zone_end & (d < HALF_WIDTH + RUNOFF_T)
    wall_far = (~road) & runoff & (d >= HALF_WIDTH + RUNOFF_T) & (d < HALF_WIDTH + RUNOFF_T + WALL_T)
    cap = (~road) & runoff & near_zone_end & (d < HALF_WIDTH + RUNOFF_T + WALL_T)
    tiles[wall_plain | wall_far | cap] = TILE_WALL
    tiles[grass_runoff] = TILE_GRASS
    tiles[road] = TILE_ASPHALT

    k_here = kappa[seg]
    inside = lat * k_here > 0
    curb = road & inside & (np.abs(k_here) > 0.09) & (d > HALF_WIDTH - 1.1)
    tiles[curb] = TILE_CURB
    tiles[road & boost_seg[seg] & (np.abs(lat / np.maximum(np.linalg.norm(abn, axis=2), 1e-9)) < 1.1)] = TILE_BOOST
    gate_d = np.abs((along + gate_step / 2) % gate_step - gate_step / 2) * ds_tiles
    gate_id = np.rint(along / gate_step).astype(int) % NCP
    is_gate = road & (gate_d < 0.6)
    tiles[is_gate & (gate_id != 0)] = TILE_GATE
    tiles[is_gate & (gate_id == 0)] = TILE_START
    # The grid border is always closed.
    border = np.zeros((G, G), dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    tiles[border & (tiles != TILE_WALL) & (d < HALF_WIDTH + RUNOFF_T + WALL_T)] = TILE_WALL

    # Metadata.
    total_curv = float(ak.sum() * ds_tiles)
    hairpins = 0
    run_turn, run_len = 0.0, 0
    sign_prev = 0
    for i in range(2 * M):  # two passes so runs that wrap are counted once
        k = float(kappa[i % M])
        sgn = (k > 0.03) - (k < -0.03)
        if sgn != 0 and sgn == sign_prev:
            run_turn += abs(k) * ds_tiles
            run_len += 1
        else:
            if i >= M and run_turn >= 2.3 and run_len * ds_tiles <= 22 and run_len < M:
                hairpins += 1
            run_turn, run_len = (abs(k) * ds_tiles, 1) if sgn != 0 else (0.0, 0)
        sign_prev = sgn
    elevation = float(height[tiles != TILE_GRASS].max() - height[tiles != TILE_GRASS].min()) / HEIGHT_UNITS
    kmax = float(ak.max())

    return Track(
        seed=seed,
        tiles=tiles,
        height=height,
        seg=seg.astype(np.uint8),
        cl=cl,
        kappa=kappa,
        length=length,
        total_curvature=total_curv,
        hairpins=hairpins,
        boosts=len(boost_starts),
        elevation=elevation,
        difficulty=_stars(length, total_curv, hairpins, kmax, elevation),
        attempt=attempt,
    )


PREVIEW_RGB = np.array(
    [
        [58, 110, 72],  # grass
        [54, 58, 66],  # asphalt
        [214, 72, 60],  # curb
        [222, 214, 196],  # wall
        [250, 190, 50],  # boost
        [90, 190, 230],  # gate
        [245, 245, 245],  # start
    ],
    dtype=np.uint8,
)


def preview(track: Track, scale: int = 6) -> np.ndarray:
    img = PREVIEW_RGB[track.tiles]
    shade = 0.8 + 0.2 * (track.height.astype(np.float32) / max(1, track.height.max()))
    img = (img * shade[..., None]).astype(np.uint8)
    img = img[::-1]  # y up
    return np.kron(img, np.ones((scale, scale, 1), dtype=np.uint8))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from PIL import Image

    assert philox4x32((0, 0, 0, 0), (0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8), "Philox KAT"
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/tracks")
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in sys.argv[2:]] or list(range(12))
    sheets = []
    for s in seeds:
        tr = generate(s)
        print(tr.meta(), "attempt", tr.attempt)
        sheets.append(preview(tr, 5))
        (out / f"track_{s}.json").write_text(tr.to_json())
    cols = 4
    rows = [np.concatenate(sheets[i : i + cols], axis=1) for i in range(0, len(sheets) - len(sheets) % cols or len(sheets), cols)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(out / "sheet.png")
