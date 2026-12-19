"""Skeleton-first procedural track generator: lattice polyomino -> polygon -> rounded loop.

    from engine.trackgen_skeleton import generate
    t = generate(seed, grid=96, half_width=2.0)   # t.cl: (N, 2) closed centreline, tiles

How it works (all loops have fixed maximum iteration counts):

1. Layout skeleton. A coarse, *non-uniform* rectilinear lattice is laid over the usable
   box: column widths and row heights are random but never below the clearance cell size
   c_min (2 * half_width + wall gap + margin), so two parallel legs of the final loop are
   always at least one road + one wall apart. A "region" of lattice cells starts as a
   random rectangle and is then reshaped by worms that carve slots inward (switchbacks,
   hairpin fingers) and grow fingers outward. Every single-cell toggle is accepted only if
   it is a topologically simple point and leaves no diagonal (checkerboard) contact, so
   the region stays one simply connected polyomino and its boundary is one simple
   rectilinear polygon: the loop is closed and clear of itself by construction.
2. Polygon shaping. The boundary is traced, collinear vertices are dropped, vertices are
   jittered (breaks the 90-degree lattice look), some corners are chamfered into two
   half-angle corners (diagonals, 45-degree kinks, staircases become slants), some long
   edges get a mid-edge kink. One long edge can be protected as the main straight.
3. Corners. Every vertex is rounded with its own radius: the tangent length is a random
   fraction of the room on its two edges (capped so neighbours never overlap), giving tight
   hairpins at one-cell finger tips (two 90-degree corners merge into one 180) and wide
   sweepers on long edges. The polyline is resampled and lightly Gaussian-smoothed, which
   eases curvature in and out of each arc (no hard arc joins).
4. Validation. The harness rules (fit, crossing via clearance, clearance, radius) are
   re-checked in-file with the same definitions; failing attempts are redrawn with a
   derived seed (at most MAX_ATTEMPTS), the last resort is a safe rounded rectangle.

Per seed a "style" s in [0, 1] interpolates between a tight, folded kart layout (small
cells, many worms, small radii) and a flowing circuit (bigger cells, few worms, a long
protected main straight, wider radii). Parameters in P were tuned by a random/CEM search
on tools.trackgen_eval seeds 0:300 against the real-track statistics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WALL = 1.25
GAP = 2.0
INNER_R = 0.8
MAX_ATTEMPTS = 14

# Tuned parameters (see module docstring). Units: c = clearance cell size in tiles,
# W = road width in tiles.
P = dict(
    cell_k0=0.9604,       # min lattice spacing = c * cell_k (kart end)
    cell_k1=1.5149,        # ... (circuit end)
    spread0=0.3642,        # extra spacing ~ c * Exp(spread) (kart end)
    spread1=0.608,
    rect_lo=0.5163,       # start rectangle size as a fraction of the lattice (min)
    worms0=9.8566,         # number of worms (kart end)
    worms1=1.8801,
    worm_len=3.8139,       # mean worm length in cells
    carve_p=0.817,       # share of worms that carve inward (rest grow outward)
    turn_p=0.1112,         # worm turn probability per step
    jitter=0.0793,        # vertex jitter, fraction of the local spacing slack
    chamfer_p=0.4147,     # probability a corner is chamfered
    chamfer_f=0.463,     # chamfer cut length as a fraction of the room
    kink_p=0.0858,        # probability a long edge gets a mid-edge kink
    kink_a=0.0573,        # kink offset as a fraction of the edge length
    tan_lo=0.3806,        # tangent length fraction of the room (min)
    tan_hi=0.9877,
    rmax_w=6.7963,         # corner radius cap in widths
    smooth_w=0.6505,
    warp=0.0626,          # smooth lattice warp amplitude, fraction of the cell size
    warp_l=7.6167,         # warp wavelength in cells
    cell_pad=0.7783,       # extra tiles added to the clearance cell size      # Gaussian smoothing of the final loop, widths
    protect_p=0.5015,      # probability (scaled by style) of a protected main straight
    style_a=0.6102,        # style ~ Beta(style_a, style_b)
    style_b=1.9303,
)


@dataclass
class Track:
    cl: np.ndarray
    grid: int
    half_width: float
    seed: int = 0
    style: float = 0.0


# ---- lattice region ---------------------------------------------------------------
_RING = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))


def _can_toggle(R: np.ndarray, i: int, j: int) -> bool:
    """Toggling cell (i, j) of padded region R keeps it one simple polyomino."""
    v = not R[i, j]  # value after toggle
    ring = [bool(R[i + a, j + b]) for a, b in _RING]
    changes = sum(ring[k] != ring[k - 1] for k in range(8))
    if changes != 2:
        return False
    four = (ring[0], ring[2], ring[4], ring[6])
    if v and not any(four):
        return False
    if (not v) and all(four):
        return False
    # no checkerboard in the four 2x2 blocks containing (i, j) after the toggle
    for a, b in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
        q = [[R[i + a + x, j + b + y] for y in (0, 1)] for x in (0, 1)]
        q[-a][-b] = v
        if q[0][0] == q[1][1] and q[0][1] == q[1][0] and q[0][0] != q[0][1]:
            return False
    return True


def _build_region(rng, nx, ny, P, style, protect):
    R = np.zeros((nx + 2, ny + 2), dtype=bool)  # padded, ring stays False
    fx = rng.uniform(P["rect_lo"], 1.0)
    fy = rng.uniform(P["rect_lo"], 1.0)
    w = max(2, int(round(fx * nx)))
    h = max(2, int(round(fy * ny)))
    x0 = rng.integers(0, nx - w + 1)
    y0 = rng.integers(0, ny - h + 1)
    R[1 + x0:1 + x0 + w, 1 + y0:1 + y0 + h] = True
    locked = np.zeros_like(R)
    if protect:  # bottom row of the rectangle and the row below it stay as they are
        locked[1 + x0:1 + x0 + w, y0:y0 + 2] = True
    locked[0, :] = locked[-1, :] = True
    locked[:, 0] = locked[:, -1] = True
    nw = P["worms0"] + (P["worms1"] - P["worms0"]) * style
    n_worms = int(rng.poisson(max(nw, 0.0)))
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for _ in range(min(n_worms, 24)):
        carve = rng.random() < P["carve_p"]
        # candidate start cells: region boundary cells (carve) or outside cells next to it
        if carve:
            cand = R[1:-1, 1:-1] & ~(R[:-2, 1:-1] & R[2:, 1:-1] & R[1:-1, :-2] & R[1:-1, 2:])
        else:
            cand = ~R[1:-1, 1:-1] & (R[:-2, 1:-1] | R[2:, 1:-1] | R[1:-1, :-2] | R[1:-1, 2:])
        cand &= ~locked[1:-1, 1:-1]
        idx = np.flatnonzero(cand)
        if len(idx) == 0:
            continue
        k = idx[rng.integers(len(idx))]
        i, j = 1 + k // ny, 1 + k % ny
        # direction: away from a neighbour with the "other" value (inward for carve)
        opts = [d for d in dirs if R[i - d[0], j - d[1]] != carve]
        d = opts[rng.integers(len(opts))] if opts else dirs[rng.integers(4)]
        L = 1 + int(rng.geometric(1.0 / max(P["worm_len"], 1.01)))
        for _step in range(min(L, 12)):
            if locked[i, j] or R[i, j] != carve or not _can_toggle(R, i, j):
                break
            if np.count_nonzero(R) <= 3 and carve:
                break
            R[i, j] = not R[i, j]
            if rng.random() < P["turn_p"]:
                d = (d[1], -d[0]) if rng.random() < 0.5 else (-d[1], d[0])
            i, j = i + d[0], j + d[1]
    return R[1:-1, 1:-1]


def _trace(R: np.ndarray) -> np.ndarray:
    """Boundary of a simple polyomino as lattice vertices, counter-clockwise."""
    nx, ny = R.shape
    Rp = np.zeros((nx + 2, ny + 2), dtype=bool)
    Rp[1:-1, 1:-1] = R
    nxt = {}
    for i, j in zip(*np.nonzero(R)):
        I, J = i + 1, j + 1
        if not Rp[I, J - 1]:
            nxt[(i, j)] = (i + 1, j)
        if not Rp[I + 1, J]:
            nxt[(i + 1, j)] = (i + 1, j + 1)
        if not Rp[I, J + 1]:
            nxt[(i + 1, j + 1)] = (i, j + 1)
        if not Rp[I - 1, J]:
            nxt[(i, j + 1)] = (i, j)
    start = next(iter(nxt))
    pts = [start]
    cur = nxt[start]
    for _ in range(len(nxt)):
        if cur == start:
            break
        pts.append(cur)
        cur = nxt[cur]
    pts = np.array(pts, dtype=np.int64)
    # drop collinear vertices
    a = np.roll(pts, 1, axis=0)
    b = np.roll(pts, -1, axis=0)
    cross = (pts[:, 0] - a[:, 0]) * (b[:, 1] - pts[:, 1]) - (pts[:, 1] - a[:, 1]) * (b[:, 0] - pts[:, 0])
    return pts[cross != 0]


# ---- polygon -> centreline ---------------------------------------------------------
def _turn(poly):
    a = poly - np.roll(poly, 1, axis=0)
    b = np.roll(poly, -1, axis=0) - poly
    ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    return ang, np.linalg.norm(b, axis=1)


def _fillet(poly, rng, P, W, rmin):
    """Round every vertex with its own radius; returns a dense closed polyline."""
    n = len(poly)
    ang, Lout = _turn(poly)
    Lin = np.roll(Lout, 1)
    th = np.abs(ang)
    tanh = np.tan(np.minimum(th, 3.0) / 2)
    room = np.minimum(Lin, Lout) / 2
    u = rng.uniform(P["tan_lo"], P["tan_hi"], n)
    # same-sign corner pairs on a short edge: use all the room -> one merged hairpin
    short = Lout < 2.2 * W * 1.6
    same = np.sign(ang) == np.sign(np.roll(ang, -1))
    hp = short & same
    u[hp] = 1.0
    u[np.roll(hp, 1)] = 1.0
    t = u * room
    r = t / np.maximum(tanh, 1e-6)
    r = np.minimum(r, P["rmax_w"] * W)
    r = np.maximum(r, np.minimum(rmin, room / np.maximum(tanh, 1e-6)))
    t = r * tanh
    out = []
    step = 0.5
    for k in range(n):
        p = poly[k]
        din = p - poly[k - 1]
        din /= np.linalg.norm(din)
        dout = poly[(k + 1) % n] - p
        dout /= np.linalg.norm(dout)
        a0 = p - din * t[k]
        sgn = 1.0 if ang[k] > 0 else -1.0
        nrm = np.array([-din[1], din[0]]) * sgn
        c = a0 + nrm * r[k]
        m = max(2, int(math.ceil(r[k] * th[k] / step)))
        phi0 = math.atan2(a0[1] - c[1], a0[0] - c[0])
        phis = phi0 + sgn * th[k] * np.arange(m) / m
        out.append(np.stack([c[0] + r[k] * np.cos(phis), c[1] + r[k] * np.sin(phis)], 1))
        b1 = p + dout * t[k]
        e = poly[(k + 1) % n] - dout * t[(k + 1) % n]
        seg = np.linalg.norm(e - b1)
        ms = max(1, int(math.ceil(seg / step)))
        out.append(b1 + (e - b1) * (np.arange(ms) / ms)[:, None])
    return np.concatenate(out)


def _resample(q, ds):
    qq = np.vstack([q, q[:1]])
    seg = np.linalg.norm(np.diff(qq, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = cum[-1]
    n = max(256, int(round(L / ds)))
    t = np.arange(n) * (L / n)
    return np.stack([np.interp(t, cum, qq[:, 0]), np.interp(t, cum, qq[:, 1])], 1), L / n


def _gauss(x, sigma):
    n = len(x)
    k = np.fft.rfftfreq(n) * 2 * np.pi
    return np.fft.irfft(np.fft.rfft(x, axis=0) * np.exp(-0.5 * (sigma * k) ** 2)[:, None], n, axis=0)


def _valid(cl, grid, hw):
    margin = hw + WALL + 0.5
    if cl.min() < margin + 0.05 or cl.max() > grid - margin - 0.05:
        return False
    W = 2 * hw
    # harness-like curvature: spacing 0.25 W, smoothing 0.5 W
    p, ds = _resample(cl, 0.25 * W)
    d = np.roll(p, -1, axis=0) - p
    th = np.arctan2(d[:, 1], d[:, 0])
    dth = np.angle(np.exp(1j * (th - np.roll(th, 1))))
    kap = np.fft.irfft(np.fft.rfft(dth / ds) * np.exp(-0.5 * ((0.5 * W / ds) * np.fft.rfftfreq(len(dth)) * 2 * np.pi) ** 2), len(dth))
    if np.abs(kap).max() * (hw + INNER_R) > 0.97:
        return False
    # clearance between points more than 4 W apart along the lap (2x subsampled)
    q = p[::2]
    n = len(q)
    kx = int(math.ceil(4.0 * W / (2 * ds)))
    if 2 * kx >= n:
        return False
    D = np.sum((q[:, None, :] - q[None, :, :]) ** 2, axis=2)
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    sep = np.minimum(sep, n - sep)
    D[sep <= kx] = np.inf
    return float(D.min()) > (W + GAP + 0.15) ** 2


def _attempt(rng, grid, hw, P):
    W = 2 * hw
    c = W + GAP + P["cell_pad"]  # clearance cell size
    margin = hw + WALL + 0.5 + 0.3
    style = float(rng.beta(P["style_a"], P["style_b"]))
    lo, hi = margin, grid - margin
    span = hi - lo
    smin = c * (P["cell_k0"] + (P["cell_k1"] - P["cell_k0"]) * style)
    spread = P["spread0"] + (P["spread1"] - P["spread0"]) * style
    jit = P["jitter"]
    # small maps (g64): fewer clearance cells fit, so shrink the extra spacing to keep
    # enough lattice lines for folded layouts (factor 1 on g96)
    room = span / c
    if room < 13.0:
        f = max(room / 13.0, 0.3) ** 2
        spread *= f
        smin = c + (smin - c) * f

    def lines():
        gaps = []
        tot = 0.0
        for _ in range(64):
            g = smin * (1.0 + rng.exponential(spread))
            if tot + g > span:
                break
            gaps.append(g)
            tot += g
        if len(gaps) < 2:
            gaps = [span / 2, span / 2]
            tot = span
        gaps = np.array(gaps) * (span / tot)  # stretch to the full span
        return lo + np.concatenate([[0.0], np.cumsum(gaps)]), gaps

    xs, gx = lines()
    ys, gy = lines()
    nx, ny = len(gx), len(gy)
    protect = rng.random() < P["protect_p"] * (0.4 + style)
    R = _build_region(rng, nx, ny, P, style, protect)
    v = _trace(R)
    if len(v) < 4:
        return None, style
    poly = np.stack([xs[v[:, 0]], ys[v[:, 1]]], 1).astype(np.float64)
    # jitter by a fraction of the slack each adjacent spacing has above c
    gxp = np.concatenate([[0], gx, [0]])
    gyp = np.concatenate([[0], gy, [0]])
    slx = np.minimum(gxp[v[:, 0]], gxp[v[:, 0] + 1])
    sly = np.minimum(gyp[v[:, 1]], gyp[v[:, 1] + 1])
    slx = np.where(slx > 0, slx, gxp[np.clip(v[:, 0], 1, nx)])
    sly = np.where(sly > 0, sly, gyp[np.clip(v[:, 1], 1, ny)])
    slx = np.maximum(slx - c, 0.0) * 0.5
    sly = np.maximum(sly - c, 0.0) * 0.5
    poly[:, 0] += rng.uniform(-1, 1, len(poly)) * slx * jit * 2
    poly[:, 1] += rng.uniform(-1, 1, len(poly)) * sly * jit * 2
    # smooth random warp of the whole layout (non-orthogonal angles, bent legs)
    for ax in range(2):
        for _m in range(3):
            lam = c * P["warp_l"] * rng.uniform(0.6, 1.6)
            ang0 = rng.uniform(0, 2 * np.pi)
            kv = np.array([np.cos(ang0), np.sin(ang0)]) * (2 * np.pi / lam)
            poly[:, ax] += P["warp"] * c * rng.uniform(0.3, 1.0) * np.sin(poly @ kv + rng.uniform(0, 2 * np.pi))
    poly = np.clip(poly, lo, hi)
    # chamfer some corners, kink some long edges
    _, Lout = _turn(poly)
    Lin = np.roll(Lout, 1)
    new = []
    n = len(poly)
    longest = int(np.argmax(Lout))
    for k in range(n):
        p = poly[k]
        room = min(Lin[k], Lout[k]) / 2
        if rng.random() < P["chamfer_p"] and room > 1.2 * W:
            f = P["chamfer_f"] * rng.uniform(0.5, 1.0) * room * 2
            a = p + (poly[k - 1] - p) / Lin[k] * f
            b = p + (poly[(k + 1) % n] - p) / Lout[k] * f
            new += [a, b]
        else:
            new.append(p)
        if k != longest and Lout[k] > 4.0 * W and rng.random() < P["kink_p"]:
            q = poly[(k + 1) % n]
            dvec = (q - p) / Lout[k]
            off = rng.uniform(-1, 1) * P["kink_a"] * Lout[k]
            off = float(np.clip(off, -0.4 * c, 0.4 * c))
            new.append(p + (q - p) * rng.uniform(0.35, 0.65) + np.array([-dvec[1], dvec[0]]) * off)
    poly = np.array(new)
    # drop near-duplicate vertices
    keep = np.linalg.norm(poly - np.roll(poly, 1, axis=0), axis=1) > 0.3
    poly = poly[keep]
    if len(poly) < 4:
        return None, style
    rmin = (hw + INNER_R) * 1.12
    q = _fillet(poly, rng, P, W, rmin)
    cl, ds = _resample(q, 0.5)
    cl = _gauss(cl, P["smooth_w"] * W / ds)
    cl, _ = _resample(cl, 0.5)
    return cl, style


def _fallback(grid, hw):
    W = 2 * hw
    m = hw + WALL + 0.5 + 0.5
    poly = np.array([[m, m], [grid - m, m], [grid - m, grid - m], [m, grid - m]], float)
    rng = np.random.Generator(np.random.Philox(key=0))
    q = _fillet(poly, rng, dict(P, tan_lo=0.5, tan_hi=0.5, rmax_w=3.0), W, 2 * W)
    return _resample(q, 0.5)[0]


def generate(seed: int, grid: int = 96, half_width: float = 2.0) -> Track:
    for a in range(MAX_ATTEMPTS):
        rng = np.random.Generator(np.random.Philox(key=[int(seed) & 0xFFFFFFFFFFFFFFFF, a]))
        cl, style = _attempt(rng, grid, half_width, P)
        # reject degenerate tiny loops (a worm ate most of the region)
        if cl is not None and a < MAX_ATTEMPTS - 1:
            lap = float(np.linalg.norm(np.diff(np.vstack([cl, cl[:1]]), axis=0), axis=1).sum())
            if lap < 1.6 * (grid - 2 * (half_width + WALL + 0.8)):
                continue
        if cl is not None and _valid(cl, grid, half_width):
            return Track(cl=cl, grid=grid, half_width=half_width, seed=seed, style=style)
    return Track(cl=_fallback(grid, half_width), grid=grid, half_width=half_width, seed=seed)
