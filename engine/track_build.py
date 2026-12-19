"""Turn a closed centreline into a playable track: tiles, gates, boosts, coins, shortcuts.

    track = build_track(cl, grid=96, half_width=2.0, seed=7)

The centreline can come from any generator (it is resampled to M equal-arc points). This
module decides everything that sits on top of it, so every generator gets the same
gameplay features:

  walls       a band along both road edges; some stretches get a grass run-off first
  curbs       on the inside of tight corners
  boost pads  short strips on straight stretches
  gates       NCP checkpoint lines; gate 0 is start/finish, on the straightest stretch
  coins       short rows on the road, off the centre line (one pickup each per lap)
  shortcuts   where two parts of the lap pass close to each other, a narrow dirt
              corridor is cut through the wall between them. The physics pays the lap
              distance it skips as progress, but dirt is slow and the mouth is narrow.

Tile ids match engine/cuda/bloxy.h.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from engine.track_ref import CHAMPIONSHIP_SEEDS, TrackRng

M = 256  # centreline points per track
NCP = 16  # checkpoint gates
KSC, NSC, KCOIN = 4, 6, 16  # must match bloxy.h
WALL_T = 1.5  # wall band thickness, tiles
RUNOFF_T = 2.0  # grass run-off width where a stretch has one
SC_HALF = 1.0  # shortcut corridor half width, tiles
HEIGHT_UNITS = 16  # uint8 height is in 1/16 tile

GRASS, ASPHALT, CURB, WALL, BOOST, GATE, START, SHORTCUT, COIN = range(9)
ROAD_LIKE = (ASPHALT, CURB, BOOST, GATE, START, COIN)


@dataclass
class Track:
    seed: int
    grid: int
    half_width: float
    tiles: np.ndarray  # (G, G) uint8, [y][x]
    height: np.ndarray  # (G, G) uint8, 1/16 tile
    seg: np.ndarray  # (G, G) uint8, nearest centreline point
    cl: np.ndarray  # (M, 2) float32
    kappa: np.ndarray  # (M,) float32 signed curvature
    length: float
    shortcuts: np.ndarray  # (KSC, NSC) float32: ax, ay, bx, by, s at a, lap distance gained
    coins: np.ndarray  # (KCOIN, 2) float32 positions, x < 0 = unused
    total_curvature: float = 0.0
    hairpins: int = 0
    boosts: int = 0
    elevation: float = 0.0
    difficulty: int = 1
    info: dict = field(default_factory=dict)

    @property
    def n_shortcuts(self) -> int:
        return int((self.shortcuts[:, 5] > 0).sum())

    @property
    def n_coins(self) -> int:
        return int((self.coins[:, 0] >= 0).sum())

    def meta(self) -> dict:
        return {
            "seed": self.seed,
            "length": round(self.length, 2),
            "total_curvature": round(self.total_curvature, 3),
            "hairpins": self.hairpins,
            "boosts": self.boosts,
            "coins": self.n_coins,
            "shortcuts": self.n_shortcuts,
            "elevation": round(self.elevation, 2),
            "difficulty": self.difficulty,
            "pool": "championship" if CHAMPIONSHIP_SEEDS[0] <= self.seed <= CHAMPIONSHIP_SEEDS[1] else "training",
        }

    def to_json(self) -> str:
        return json.dumps(
            {
                "meta": self.meta(),
                "grid": self.grid,
                "tiles": self.tiles.flatten().tolist(),
                "height": self.height.flatten().tolist(),
                "seg": self.seg.flatten().tolist(),
                "kappa": np.round(self.kappa, 4).tolist(),
                "half_width": self.half_width,
                "height_units": HEIGHT_UNITS,
                "gates": NCP,
                "centerline": np.round(self.cl, 3).tolist(),
                "shortcuts": np.round(self.shortcuts[self.shortcuts[:, 5] > 0], 3).tolist(),
                "coins": self.coins[self.coins[:, 0] >= 0].tolist(),
            }
        )


STAR_THRESHOLDS = (2.36, 3.55, 5.2, 6.61)  # score needed for 2, 3, 4, 5 stars


def difficulty_score(lap_w: float, total_curv: float, hairpins: int, kmax_w: float) -> float:
    """Higher = harder: more turning per lap, more hairpins, tighter tightest corner, longer lap."""
    return 0.55 * (total_curv / (2 * math.pi) - 1.0) + 0.45 * hairpins + 1.2 * kmax_w + 0.012 * lap_w


def stars(lap_w: float, total_curv: float, hairpins: int, kmax_w: float) -> int:
    score = difficulty_score(lap_w, total_curv, hairpins, kmax_w)
    return 1 + sum(score >= t for t in STAR_THRESHOLDS)


def resample_closed(cl: np.ndarray, m: int) -> tuple[np.ndarray, float]:
    """m points at equal arc length along the closed polyline; returns (points, length)."""
    p = np.asarray(cl, dtype=np.float64)
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(cum[-1])
    s = np.arange(m) * (length / m)
    q = np.vstack([p, p[:1]])
    return np.stack([np.interp(s, cum, q[:, 0]), np.interp(s, cum, q[:, 1])], axis=1), length


def _curvature(cl: np.ndarray, ds: float) -> np.ndarray:
    d = np.roll(cl, -1, axis=0) - cl
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = (ang - np.roll(ang, 1) + np.pi) % (2 * np.pi) - np.pi
    k = turn / ds
    return (np.roll(k, 1) + 2 * k + np.roll(k, -1)) / 4  # light smoothing


def _seg_dist(px, py, a, b):
    """Distance from points (px, py) to segment a-b, and the projection parameter 0..1."""
    e = b - a
    t = np.clip(((px - a[0]) * e[0] + (py - a[1]) * e[1]) / max(float(e @ e), 1e-9), 0.0, 1.0)
    return np.hypot(px - (a[0] + t * e[0]), py - (a[1] + t * e[1])), t


def _find_shortcuts(cl, tang, ds, length, hw, rng: TrackRng, want: int):
    """Pairs (i, j): leave the road at point i, rejoin at point j further round the lap."""
    m = len(cl)
    idx = np.arange(m)
    gap = (idx[None, :] - idx[:, None]) % m  # points skipped going i -> j
    gain = gap * ds
    diff = cl[None, :, :] - cl[:, None, :]
    dist = np.linalg.norm(diff, axis=2)
    u = diff / np.maximum(dist, 1e-9)[..., None]
    fwd_a = (u * tang[:, None, :]).sum(2)  # how much the corridor points along the road at a
    fwd_b = (u * tang[None, :, :]).sum(2)
    ok = (
        (gain > 0.08 * length) & (gain < 0.40 * length)
        & (dist > 2 * hw + 1.5) & (dist < 2 * hw + 8.0)
        & (gain > 3.0 * dist + 6.0)
        & (fwd_a > -0.35) & (fwd_b > -0.35)
    )
    worth = np.where(ok, gain - 3.0 * dist + 4.0 * (fwd_a + fwd_b), -np.inf)
    out: list[tuple[int, int]] = []
    for trial in range(40):
        if len(out) >= want or not np.isfinite(worth).any():
            break
        i, j = np.unravel_index(int(np.argmax(worth)), worth.shape)
        worth[max(0, i - 3):i + 4, max(0, j - 3):j + 4] = -np.inf
        a, b = cl[i], cl[j]
        # The corridor must only pass the two roads it joins: no third stretch nearby.
        t = np.linspace(0.0, 1.0, 12)[:, None]
        pts = a[None, :] * (1 - t) + b[None, :] * t
        d_all = np.linalg.norm(pts[:, None, :] - cl[None, :, :], axis=2)
        near = int(math.ceil((dist[i, j] + 2.0) / ds))
        far = (np.minimum((idx - i) % m, (i - idx) % m) > near) & (np.minimum((idx - j) % m, (j - idx) % m) > near)
        if far.any() and d_all[:, far].min() < hw + WALL_T + SC_HALF + 0.5:
            continue
        # Shortcuts may not overlap or nest.
        span = set(((i + np.arange(int(gap[i, j]) + 1)) % m).tolist())
        if any(span & s for _, _, s in out):
            continue
        if rng.u(200 + trial) < 0.25:  # not every chance becomes a shortcut
            continue
        out.append((int(i), int(j), span))
    return [(i, j) for i, j, _ in out]


def build_track(cl_raw: np.ndarray, grid: int, half_width: float, seed: int, m: int = M) -> Track:
    G, hw, w = grid, float(half_width), 2.0 * float(half_width)
    rng = TrackRng(seed)
    f32 = np.float32
    cl, length = resample_closed(cl_raw, m)
    # Counter-clockwise always (the generators may return either sense).
    if 0.5 * np.sum(cl[:, 0] * np.roll(cl[:, 1], -1) - np.roll(cl[:, 0], -1) * cl[:, 1]) < 0:
        cl = cl[::-1].copy()
    ds = length / m
    kappa = _curvature(cl, ds)

    # Start/finish on the straightest stretch: point 0 is the start line.
    ak = np.abs(kappa)
    span = max(4, int(round(6.0 / ds)))
    win = sum(np.roll(ak, -j) for j in range(-span, 2 * span + 1))
    start = int(np.argmin(win))
    cl = np.roll(cl, -start, axis=0)
    kappa = np.roll(kappa, -start)
    ak = np.abs(kappa)
    nxt = np.roll(cl, -1, axis=0)
    tang = (nxt - cl) / np.maximum(np.linalg.norm(nxt - cl, axis=1), 1e-9)[:, None]
    gate_step = m // NCP

    # ---- per-tile nearest centreline segment --------------------------------------
    c = np.arange(G, dtype=np.float64) + 0.5
    yy, xx = np.meshgrid(c, c, indexing="ij")
    best_d = np.full((G, G), np.inf)
    seg = np.zeros((G, G), dtype=np.int64)
    best_t = np.zeros((G, G))
    for i in range(m):  # m passes over a (G, G) grid keeps memory small
        d, t = _seg_dist(xx, yy, cl[i], nxt[i])
        better = d < best_d
        best_d[better], seg[better], best_t[better] = d[better], i, t[better]
    d = best_d
    rel_x, rel_y = xx - cl[seg, 0], yy - cl[seg, 1]
    lat = tang[seg, 0] * rel_y - tang[seg, 1] * rel_x  # > 0: left of travel
    along = seg + best_t

    # ---- run-off zones and boost strips ---------------------------------------------
    n_zone = 8
    zone_pts = m // n_zone
    zone_runoff = np.array([rng.u(40 + z) < 0.35 for z in range(n_zone)])
    boost_len = max(2, int(round(3.5 / ds)))
    n_boost_want = 1 + int(rng.u(50) * 3)
    boost_starts: list[int] = []
    for trial in range(16):
        if len(boost_starts) >= n_boost_want:
            break
        p = gate_step // 2 + int(rng.u(51 + trial) * (m - gate_step))
        stretch = (p + np.arange(-boost_len, 2 * boost_len)) % m
        if ak[stretch].max() * w > 0.36:
            continue
        if any(min(abs(p - q), m - abs(p - q)) * ds < 12.0 for q in boost_starts):
            continue
        if any(((p + j) % gate_step) == 0 for j in range(-1, boost_len + 1)):
            continue
        boost_starts.append(p)
    boost_seg = np.zeros(m, dtype=bool)
    for p in boost_starts:
        boost_seg[(p + np.arange(boost_len)) % m] = True

    # ---- tiles ---------------------------------------------------------------------------
    tiles = np.zeros((G, G), dtype=np.uint8)
    zone = np.minimum(seg // zone_pts, n_zone - 1)
    runoff = zone_runoff[zone]
    zone_pos = (along - zone * zone_pts) * ds
    near_zone_end = (zone_pos < WALL_T) | (zone_pos > zone_pts * ds - WALL_T)
    road = d < hw
    wall_plain = ~road & (d < hw + WALL_T) & (~runoff | near_zone_end)
    wall_far = ~road & runoff & (d >= hw + RUNOFF_T) & (d < hw + RUNOFF_T + WALL_T)
    cap = ~road & runoff & near_zone_end & (d < hw + RUNOFF_T + WALL_T)
    tiles[wall_plain | wall_far | cap] = WALL
    tiles[road] = ASPHALT
    k_here = kappa[seg]
    curb = road & (lat * k_here > 0) & (np.abs(k_here) * w > 0.45) & (d > hw - 1.1)
    tiles[curb] = CURB
    tiles[road & boost_seg[seg] & (np.abs(lat) < min(1.1, 0.55 * hw))] = BOOST
    gate_d = np.abs((along + gate_step / 2) % gate_step - gate_step / 2) * ds
    gate_id = np.rint(along / gate_step).astype(int) % NCP
    is_gate = road & (gate_d < 0.6)
    tiles[is_gate & (gate_id != 0)] = GATE
    tiles[is_gate & (gate_id == 0)] = START
    border = np.zeros((G, G), dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    tiles[border & (tiles != WALL) & (d < hw + RUNOFF_T + WALL_T)] = WALL

    # ---- shortcuts -------------------------------------------------------------------------
    shortcuts = np.zeros((KSC, NSC), dtype=f32)
    want = int(rng.u(199) * 3)  # 0, 1 or 2 per track when the layout offers them
    for k, (i, j) in enumerate(_find_shortcuts(cl, tang, ds, length, hw, rng, want)):
        a, b = cl[i], cl[j]
        u = (b - a) / np.linalg.norm(b - a)
        ae, be = a + u * hw, b - u * hw  # where the corridor meets the two road edges
        dc, _ = _seg_dist(xx, yy, ae - 0.6 * u, be + 0.6 * u)
        not_road = ~np.isin(tiles, ROAD_LIKE)
        tiles[(dc < SC_HALF) & not_road] = SHORTCUT
        ds_, _ = _seg_dist(xx, yy, ae, be)
        tiles[(ds_ < SC_HALF + 1.4) & (tiles == GRASS)] = WALL
        shortcuts[k] = (ae[0], ae[1], be[0], be[1], i * ds, ((j - i) % m) * ds)

    # ---- coins: short rows off the centre line ---------------------------------------------
    coins = np.full((KCOIN, 2), -1.0, dtype=f32)
    n_coin = 0
    step = max(1, int(round(2.0 / ds)))
    for row in range(5):
        p = int(rng.u(300 + 2 * row) * m)
        side = (-0.5, 0.0, 0.5)[int(rng.u(301 + 2 * row) * 3) % 3] * hw
        for q in range(3 + int(rng.u(320 + row) * 2)):
            if n_coin >= KCOIN:
                break
            i = (p + q * step) % m
            pos = cl[i] + side * np.array([-tang[i, 1], tang[i, 0]])
            tx, ty = int(pos[0]), int(pos[1])
            if 0 <= tx < G and 0 <= ty < G and tiles[ty, tx] == ASPHALT:
                tiles[ty, tx] = COIN
                coins[n_coin] = (tx + 0.5, ty + 0.5)
                n_coin += 1

    # ---- terrain (three low waves; the look keeps the road itself flat) ----------------------
    elev = 1.5 * float(rng.u(60)) ** 2
    terr = np.zeros((G, G))
    for j in range(3):
        lam = 26 + 30 * float(rng.u(61 + 3 * j))
        ang = 2 * math.pi * float(rng.u(62 + 3 * j))
        ph = 2 * math.pi * float(rng.u(63 + 3 * j))
        terr += np.sin(2 * math.pi / lam * (xx * math.cos(ang) + yy * math.sin(ang)) + ph)
    height = np.clip(np.rint((terr / 3 + 1) / 2 * elev * HEIGHT_UNITS), 0, 255).astype(np.uint8)

    # ---- metadata ------------------------------------------------------------------------------
    total_curv = float(ak.sum() * ds)
    hairpins, run_turn, run_len, sign_prev = 0, 0.0, 0, 0
    for i in range(2 * m):  # two passes so a run that wraps is counted once
        kk = float(kappa[i % m])
        sgn = (kk * w > 0.16) - (kk * w < -0.16)
        if sgn != 0 and sgn == sign_prev:
            run_turn += abs(kk) * ds
            run_len += 1
        else:
            if i >= m and run_turn >= 2.6 and run_len * ds <= 4.5 * w and run_len < m:
                hairpins += 1
            run_turn, run_len = (abs(kk) * ds, 1) if sgn != 0 else (0.0, 0)
        sign_prev = sgn
    used = tiles != GRASS
    elevation = float(height[used].max() - height[used].min()) / HEIGHT_UNITS if used.any() else 0.0

    return Track(
        seed=seed, grid=G, half_width=hw, tiles=tiles, height=height, seg=seg.astype(np.uint8),
        cl=cl.astype(f32), kappa=kappa.astype(f32), length=length, shortcuts=shortcuts, coins=coins,
        total_curvature=total_curv, hairpins=hairpins, boosts=len(boost_starts), elevation=elevation,
        difficulty=stars(length / w, total_curv, hairpins, float(ak.max()) * w),
        info={"difficulty_score": difficulty_score(length / w, total_curv, hairpins, float(ak.max()) * w)},
    )


PREVIEW_RGB = np.array(
    [[58, 110, 72], [54, 58, 66], [214, 72, 60], [222, 214, 196], [250, 190, 50],
     [90, 190, 230], [245, 245, 245], [150, 112, 70], [255, 222, 70]],
    dtype=np.uint8,
)


def preview(track: Track, scale: int = 6) -> np.ndarray:
    """Top-down RGB picture of the tile map (y up)."""
    img = PREVIEW_RGB[track.tiles][::-1]
    return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
