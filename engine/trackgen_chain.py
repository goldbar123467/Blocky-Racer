"""Element-chain track generator learned from real circuits.

    from engine.trackgen_chain import generate
    t = generate(seed, grid=96, half_width=2.0)   # t.cl: (N, 2) closed centreline, tiles

How it works (all lengths in road widths W = 2 * half_width tiles until the last step):

1. Character. Each seed picks a model: "kart" (tight, folded, many hairpins) or "circuit"
   (fewer, wider corners and one long main straight), plus a corner count.
2. Corner chain. Corners are sampled from a first-order Markov chain over 10 classes
   (turn sign relative to the loop x 5 angle bins: kink <30, medium 30-75, ninety 75-120,
   sharp 120-150, hairpin >150 deg). Transition tables, the per-class angle and radius
   quantiles, the straight-gap quantiles (same-sign vs opposite-sign neighbours) and the
   main-straight fraction were fitted from data/real_tracks/tokens.json (189 kart tracks;
   44 F1/road circuits) and are embedded below. While sampling, the class probabilities
   are steered so the running heading stays near the ideal 360 deg * k / n, then the
   with-loop corners are rescaled so the lap turns exactly +360 deg.
3. Corner shape. Each corner is clothoid-arc-clothoid: curvature ramps linearly over a
   fraction TRANS of the corner arc, holds, and ramps down, so kappa(s) is continuous and
   piecewise linear over the whole lap.
4. Closure. With headings fixed, the end-point gap is linear in the straight lengths and
   in a per-corner uniform scale. A bounded active-set projection (fixed iterations) finds
   the closest lengths/scales (weighted) that close the loop exactly within their boxes.
5. Fit and validate. Sample the centreline at equal arc length, pick the rotation with the
   smallest square extent, shrink straights (then a small uniform scale) to fit the grid,
   check self-clearance and tightest radius; on failure redraw (fixed attempt budget),
   with a guaranteed-valid stadium oval as last resort.

numpy only, deterministic from the seed (Philox), bounded work per track.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WALL = 1.25           # must match tools.trackgen_eval
GAP = 2.0
INNER_R = 0.8
CLEAR_ARC_W = 4.0
DS_W = 0.25           # output spacing (widths)
MAX_ATTEMPTS = 60
BOX_REF = 22.1        # usable box (widths) at grid 96, half width 2
GEOM_TRIES = 3       # gap/scale redraws per corner chain before a new chain is drawn

# ---- tunable parameters (set by the offline search, out/trackgen/chain/search.py) -----
P = dict(
    p_circ=0.42,          # probability of the circuit model
    k_nlo=10, k_nhi=13,   # kart corner count range
    c_nlo=5, c_nhi=10,    # circuit corner count range
    k_gap=1.076, c_gap=0.119,  # straight-gap scale per model
    k_main=1.196, c_main=0.839,  # main-straight fraction scale per model
    k_rad=1.068, c_rad=0.653,  # corner radius scale per model
    trans=0.19,           # clothoid ramp fraction of each corner arc (each side)
    steer=263.6,          # heading steering sigma (deg)
    maxfix=0.245,         # max relative rescale of corner angles for heading closure
    w_corner=6.0,         # closure cost of changing a corner (vs straights)
    rad_u_corr=0.0,       # correlation of radius quantile with angle quantile
    n_pow=0.35, g_pow=0.5,  # small grids: corner count and gaps scale with (box / BOX_REF)^pow
)

# ---- constants fitted from data/real_tracks/tokens.json (out/trackgen/chain/fit.py) ----
KART_T = [[0.019, 0.045, 0.062, 0.01, 0.028, 0.105, 0.122, 0.122, 0.079, 0.407], [0.026, 0.034, 0.051, 0.013, 0.088, 0.092, 0.159, 0.134, 0.084, 0.32], [0.038, 0.062, 0.05, 0.05, 0.093, 0.044, 0.123, 0.123, 0.087, 0.33], [0.044, 0.03, 0.058, 0.03, 0.058, 0.03, 0.112, 0.085, 0.112, 0.441], [0.028, 0.09, 0.066, 0.016, 0.024, 0.039, 0.101, 0.07, 0.036, 0.53], [0.123, 0.167, 0.063, 0.01, 0.089, 0.123, 0.071, 0.08, 0.08, 0.193], [0.073, 0.208, 0.085, 0.047, 0.132, 0.018, 0.077, 0.14, 0.056, 0.165], [0.072, 0.124, 0.068, 0.038, 0.12, 0.049, 0.128, 0.161, 0.064, 0.176], [0.074, 0.195, 0.106, 0.066, 0.074, 0.058, 0.139, 0.179, 0.034, 0.074], [0.062, 0.131, 0.111, 0.046, 0.249, 0.044, 0.103, 0.137, 0.038, 0.079]]
KART_ANG = [[10.0, 11.6, 13.9, 15.6, 17.9, 19.8, 21.8, 23.9, 25.1, 27.8, 29.2], [30.2, 34.0, 37.8, 42.8, 48.1, 52.3, 56.4, 61.6, 65.6, 69.8, 74.7], [75.0, 77.9, 80.6, 85.9, 87.5, 92.4, 97.7, 100.7, 105.8, 112.8, 119.4], [120.0, 122.7, 126.2, 131.3, 134.1, 135.6, 138.1, 140.2, 143.0, 145.9, 149.2], [150.3, 158.6, 168.6, 175.5, 177.6, 180.5, 188.9, 200.0, 214.2, 228.8, 309.3], [10.2, 11.5, 13.7, 15.3, 16.9, 20.0, 22.9, 25.4, 26.8, 28.0, 29.8], [30.1, 36.2, 40.5, 44.4, 48.8, 55.8, 59.7, 63.2, 67.8, 72.3, 74.8], [75.0, 77.3, 81.3, 85.5, 87.7, 90.7, 96.4, 101.2, 108.1, 113.4, 119.7], [120.0, 121.7, 123.7, 126.2, 130.1, 133.0, 136.9, 139.6, 142.6, 146.5, 149.6], [150.0, 164.3, 172.2, 177.0, 180.1, 186.9, 193.1, 202.7, 215.5, 241.1, 416.9]]
KART_RAD = [[2.94, 3.75, 4.07, 4.39, 4.63, 4.92, 5.61, 6.36, 6.84, 7.5, 9.23], [1.45, 2.11, 2.31, 2.53, 2.85, 3.05, 3.29, 3.57, 3.82, 4.59, 8.16], [1.23, 1.66, 1.84, 1.99, 2.18, 2.29, 2.44, 2.68, 3.01, 3.4, 5.71], [1.15, 1.35, 1.48, 1.58, 1.69, 1.83, 1.96, 2.15, 2.33, 3.08, 3.83], [0.89, 1.29, 1.49, 1.61, 1.68, 1.81, 1.93, 2.13, 2.39, 2.65, 3.68], [2.89, 3.71, 4.27, 4.57, 5.17, 5.44, 5.72, 6.07, 6.49, 6.99, 9.33], [1.39, 2.22, 2.53, 2.76, 2.98, 3.23, 3.49, 3.76, 4.07, 4.45, 7.42], [1.39, 1.75, 1.95, 2.08, 2.22, 2.38, 2.63, 2.91, 3.26, 3.66, 5.32], [1.17, 1.41, 1.55, 1.64, 1.93, 2.08, 2.24, 2.47, 2.6, 2.86, 4.07], [1.06, 1.38, 1.53, 1.66, 1.79, 1.92, 2.09, 2.3, 2.54, 2.96, 5.02]]
KART_GAP_SAME = [1.0, 1.75, 2.0, 2.5, 3.24, 4.0, 4.99, 5.75, 7.5, 9.37, 24.73]
KART_GAP_OPP = [0.0, 0.25, 0.25, 0.25, 0.5, 0.75, 1.25, 1.75, 3.0, 5.24, 20.23]
KART_MAINF = [0.006, 0.064, 0.082, 0.098, 0.108, 0.121, 0.132, 0.145, 0.157, 0.184, 0.312]
CIRC_T = [[0.266, 0.118, 0.036, 0.02, 0.02, 0.102, 0.102, 0.2, 0.102, 0.036], [0.075, 0.13, 0.066, 0.039, 0.02, 0.057, 0.277, 0.213, 0.084, 0.039], [0.064, 0.064, 0.079, 0.018, 0.018, 0.094, 0.23, 0.321, 0.064, 0.048], [0.052, 0.183, 0.009, 0.009, 0.052, 0.052, 0.183, 0.27, 0.096, 0.096], [0.055, 0.145, 0.055, 0.009, 0.009, 0.1, 0.145, 0.236, 0.009, 0.236], [0.016, 0.236, 0.085, 0.003, 0.044, 0.249, 0.112, 0.153, 0.016, 0.085], [0.07, 0.177, 0.147, 0.032, 0.032, 0.085, 0.2, 0.131, 0.04, 0.085], [0.115, 0.138, 0.153, 0.047, 0.032, 0.077, 0.176, 0.206, 0.055, 0.002], [0.03, 0.18, 0.03, 0.08, 0.005, 0.18, 0.255, 0.13, 0.08, 0.03], [0.086, 0.276, 0.086, 0.059, 0.114, 0.114, 0.114, 0.086, 0.032, 0.032]]
CIRC_ANG = [[10.2, 11.3, 12.5, 14.5, 15.4, 16.9, 19.6, 23.1, 24.9, 28.0, 29.6], [30.6, 36.4, 40.2, 44.6, 48.9, 52.7, 58.6, 63.6, 66.1, 69.8, 74.5], [75.4, 78.1, 79.5, 82.8, 86.7, 91.4, 102.2, 106.3, 109.4, 114.8, 118.3], [120.8, 121.8, 123.9, 127.6, 132.8, 133.6, 138.2, 140.6, 144.5, 144.7, 149.9], [150.8, 151.2, 154.5, 161.1, 164.7, 170.1, 171.5, 175.8, 176.0, 194.0, 238.4], [10.1, 11.3, 12.0, 13.2, 14.0, 15.7, 18.5, 20.5, 21.8, 25.4, 29.1], [30.1, 35.4, 40.1, 46.2, 49.7, 55.7, 59.5, 62.0, 66.4, 69.8, 74.5], [75.4, 78.8, 81.6, 83.9, 85.8, 87.1, 89.1, 94.4, 102.0, 111.9, 119.4], [120.2, 122.5, 125.3, 127.2, 129.0, 130.5, 132.8, 137.2, 138.4, 144.0, 148.6], [151.2, 153.8, 157.5, 162.0, 165.7, 171.2, 173.8, 178.0, 191.8, 202.1, 303.4]]
CIRC_RAD = [[3.07, 4.89, 5.65, 6.38, 6.81, 7.19, 7.34, 7.57, 8.35, 8.84, 9.95], [1.98, 3.02, 3.81, 4.37, 4.77, 5.17, 5.71, 6.09, 6.46, 7.73, 10.46], [1.65, 2.0, 2.39, 2.6, 2.73, 3.51, 3.9, 4.57, 5.33, 7.36, 9.26], [1.96, 2.34, 2.45, 2.67, 2.87, 3.7, 3.97, 4.74, 5.55, 6.01, 7.34], [1.18, 2.91, 3.11, 3.71, 3.95, 4.01, 4.19, 4.5, 4.79, 5.0, 6.76], [4.4, 5.41, 5.92, 6.21, 6.71, 7.22, 7.44, 7.77, 8.35, 8.92, 10.62], [1.87, 3.01, 3.56, 4.34, 4.75, 5.09, 5.61, 6.21, 6.99, 7.88, 10.76], [1.69, 2.16, 2.35, 2.58, 2.92, 3.28, 3.67, 4.2, 5.24, 6.55, 9.01], [1.45, 2.07, 2.23, 2.39, 2.57, 2.92, 3.17, 3.34, 4.7, 5.61, 8.35], [1.42, 1.89, 2.96, 3.63, 4.08, 4.34, 5.02, 5.2, 5.41, 5.69, 7.13]]
CIRC_GAP_SAME = [1.25, 1.75, 3.25, 5.5, 8.0, 11.99, 16.5, 26.99, 33.49, 50.74, 171.96]
CIRC_GAP_OPP = [0.0, 0.75, 1.7, 3.0, 4.75, 7.38, 11.6, 16.21, 22.55, 37.76, 114.73]
CIRC_MAINF = [0.129, 0.153, 0.177, 0.189, 0.205, 0.212, 0.235, 0.25, 0.262, 0.3, 1.0]


@dataclass
class Track:
    cl: np.ndarray
    grid: int
    half_width: float
    seed: int = 0
    model: str = ""
    attempts: int = 0


def _rows(t):
    t = np.asarray(t, dtype=np.float64)
    return t / t.sum(1, keepdims=True)


def _pick(rng, w):
    c = np.cumsum(w)
    return min(int(np.searchsorted(c, rng.random() * c[-1], side='right')), len(w) - 1)


def _model(name):
    if name == "kart":
        return (_rows(KART_T), np.asarray(KART_ANG), np.asarray(KART_RAD),
                np.asarray(KART_GAP_SAME), np.asarray(KART_GAP_OPP), np.asarray(KART_MAINF))
    return (np.asarray(CIRC_T), np.asarray(CIRC_ANG), np.asarray(CIRC_RAD),
            np.asarray(CIRC_GAP_SAME), np.asarray(CIRC_GAP_OPP), np.asarray(CIRC_MAINF))


_MODELS = {}
_QX = np.linspace(0.0, 1.0, 11)


def _q(table, u):
    return np.interp(u, _QX, table)


def _sample_chain(rng, mdl, n, steer):
    T, ANG, RAD, *_ = mdl
    mean_ang = ANG[:, 5] * np.where(np.arange(10) >= 5, 1.0, -1.0)
    st = int(rng.integers(10))
    for _ in range(3):
        st = _pick(rng, T[st])
    states, angs, uas = [], [], []
    H = 0.0
    for k in range(n):
        tgt = 360.0 * (k + 1) / n
        w = T[st] * np.exp(-0.5 * ((H + mean_ang - tgt) / steer) ** 2) + 1e-12
        st = _pick(rng, w)
        ua = rng.random()
        a = _q(ANG[st], ua) * (1.0 if st >= 5 else -1.0)
        H += a
        states.append(st); angs.append(a); uas.append(ua)
    return np.array(states), np.array(angs), np.array(uas)


def _corner_unit(theta, arc, f, m=24):
    """Displacement (local frame, entry heading 0) of trapezoid-curvature corners at unit scale."""
    peak = theta / (arc * (1.0 - f))
    s = (np.arange(m) + 0.5)[None, :] / m * arc[:, None]
    ramp = f * arc[:, None]
    k = peak[:, None] * np.clip(np.minimum(s, arc[:, None] - s) / ramp, 0.0, 1.0)
    h = np.cumsum(k, axis=1) * (arc[:, None] / m) - 0.5 * k * (arc[:, None] / m)
    ds = arc[:, None] / m
    return np.stack([(np.cos(h) * ds).sum(1), (np.sin(h) * ds).sum(1)], axis=1)


def _solve(A, x0, w, lo, hi, iters=8):
    """min sum w (x - x0)^2  s.t.  A x = 0, lo <= x <= hi (bounded active set)."""
    x0 = np.clip(x0, lo, hi)
    free = np.ones(len(x0), bool)
    x = x0.copy()
    winv = 1.0 / w
    for _ in range(iters):
        Af = A[:, free]
        M = (Af * winv[free]) @ Af.T
        r = A[:, ~free] @ x[~free] + Af @ x0[free]
        try:
            mu = np.linalg.solve(M, -r)
        except np.linalg.LinAlgError:
            return None
        x[free] = x0[free] + winv[free] * (Af.T @ mu)
        bad = free & ((x < lo - 1e-9) | (x > hi + 1e-9))
        if not bad.any():
            break
        x = np.clip(x, lo, hi)
        free &= ~bad
        if not free.any():
            break
    if np.linalg.norm(A @ x) > 1e-3:
        return None
    return x


def _sequence(rng, mdl, name, n, rmin):
    """Corner chain: (signed angles deg, mean radii W) closing heading at +360, or None."""
    T, ANG, RAD, GS, GO, MF = mdl
    pre = "k_" if name == "kart" else "c_"
    states, ang, ua = _sample_chain(rng, mdl, n, P["steer"])
    sp = ang[ang > 0].sum()
    sn = ang[ang < 0].sum()
    if sp <= 0:
        return None
    t = (sp + sn - 360.0) / (sp - sn)        # pos *= 1-t, neg *= 1+t  ->  sum = 360
    if abs(t) > P["maxfix"]:
        return None
    ang = np.where(ang > 0, ang * (1 - t), ang * (1 + t))
    if np.any(np.abs(ang) > 330):
        return None
    c = P["rad_u_corr"]
    ur = np.clip(c * ua + (1.0 - c) * rng.random(n), 0.0, 1.0)
    R = np.array([_q(RAD[s], u) for s, u in zip(states, ur)]) * P[pre + "rad"]
    R = np.maximum(R, rmin / (1.0 - P["trans"]))
    return ang, R


def _build(rng, mdl, name, seq, rmin, gap_mul):
    """Geometry for one corner chain: (knots S, kappa K) of the closed curvature profile or None."""
    T, ANG, RAD, GS, GO, MF = mdl
    pre = "k_" if name == "kart" else "c_"
    ang, R = seq
    n = len(ang)
    f = P["trans"]
    th = np.radians(ang)
    arc = R * np.abs(th)
    d = _corner_unit(th, arc, f)                       # (n, 2) local
    # headings: main straight at 0, corner i entry = cumsum before i
    hin = np.concatenate([[0.0], np.cumsum(th)[:-1]])
    hout = np.cumsum(th)
    cs, sn = np.cos(hin), np.sin(hin)
    dg = np.stack([cs * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + cs * d[:, 1]], axis=1)
    # gaps after corners 0..n-2 (gap after last corner is the main straight)
    same = np.sign(ang[:-1]) == np.sign(ang[1:])
    ug = rng.random(n - 1)
    g = np.where(same, _q(GS, ug), _q(GO, ug)) * P[pre + "gap"] * gap_mul
    g = np.where(same, np.maximum(g, 1.2), g)
    mf = min(0.45, _q(MF, rng.random()) * P[pre + "main"])
    rest = arc.sum() + g.sum()
    Lm = mf / (1 - mf) * rest
    Lm = max(Lm, 2.0)
    # variables: [Lmain, g_0..g_{n-2}, s_0..s_{n-1}] (s in length units: s*arc)
    ug_dir = np.stack([np.cos(hout[:-1]), np.sin(hout[:-1])], axis=0)
    A = np.concatenate([np.array([[1.0], [0.0]]), ug_dir, (dg / arc[:, None]).T], axis=1)
    x0 = np.concatenate([[Lm], g, arc])
    w = np.concatenate([[0.5 / (Lm + 1)], 1.0 / (g + 1.0), P["w_corner"] / (arc + 1.0)])
    slo = np.maximum(0.8, rmin / (R * (1 - f)))
    lo = np.concatenate([[max(2.0, 0.6 * Lm)], np.where(same, 1.0, 0.0), arc * slo])
    hi = np.concatenate([[max(4.0, 2.0 * Lm)], g * 3.0 + 3.0, arc * np.maximum(1.4, slo)])
    x = _solve(A, x0, w, lo, hi)
    if x is None:
        return None
    Lm, g, arcs = x[0], x[1:n], x[n:]
    # piecewise-linear curvature knots
    peak = th / (arcs * (1 - f))
    S, K = [0.0], [0.0]
    t = 0.0
    for i in range(n):
        a = arcs[i]
        for ds_, k_ in ((f * a, peak[i]), ((1 - 2 * f) * a, peak[i]), (f * a, 0.0)):
            t += ds_; S.append(t); K.append(k_)
        gi = g[i] if i < n - 1 else Lm
        if gi > 1e-9:
            t += gi; S.append(t); K.append(0.0)
    return np.array(S), np.array(K)


def _sample(S, K, ds):
    L = S[-1]
    N = max(256, int(round(L / ds)))
    s = np.arange(N) * (L / N)
    dS = np.diff(S)
    Hk = np.concatenate([[0.0], np.cumsum(0.5 * (K[1:] + K[:-1]) * dS)])
    j = np.clip(np.searchsorted(S, s, side="right") - 1, 0, len(dS) - 1)
    u = s - S[j]
    slope = (K[j + 1] - K[j]) / np.maximum(dS[j], 1e-12)
    h = Hk[j] + K[j] * u + 0.5 * slope * u * u
    hm = h + 0.5 * (L / N) * (np.interp(s + 0.5 * L / N, S, K))  # midpoint heading
    step = L / N
    dx = np.cos(hm) * step
    dy = np.sin(hm) * step
    p = np.stack([np.concatenate([[0.0], np.cumsum(dx)[:-1]]),
                  np.concatenate([[0.0], np.cumsum(dy)[:-1]])], axis=1)
    err = np.array([dx.sum(), dy.sum()])
    p -= (np.arange(N) / N)[:, None] * err[None, :]
    return p, step


def _min_clear(p, step, sub=2):
    q = p[::sub]
    n = len(q)
    k = int(np.ceil(CLEAR_ARC_W / (step * sub)))
    if 2 * k >= n:
        return 0.0
    d2 = ((q[:, None, :] - q[None, :, :]) ** 2).sum(-1)
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    sep = np.minimum(sep, n - sep)
    d2[sep <= k] = np.inf
    return float(np.sqrt(d2.min()))


_ROT = np.radians(np.arange(0, 90, 7.5))


def _best_rot(p):
    c, s = np.cos(_ROT), np.sin(_ROT)
    x = p[:, 0:1] * c - p[:, 1:2] * s
    y = p[:, 0:1] * s + p[:, 1:2] * c
    ext = np.maximum(x.max(0) - x.min(0), y.max(0) - y.min(0))
    i = int(np.argmin(ext))
    return np.stack([x[:, i], y[:, i]], axis=1), float(ext[i])


def _oval(box, W, rmin):
    """Guaranteed-valid fallback: stadium oval inside the box (widths)."""
    R = max(rmin * 1.3, min(2.5, box * 0.2))
    Ls = max(1.0, box * 0.8 - 2 * R)
    S = [0.0]; K = [0.0]
    t = 0.0
    for _ in range(2):
        for ds_, k_ in ((Ls, 0.0), (0.3 * np.pi * R, 1 / (0.85 * R)),
                        (0.7 * np.pi * R - 0.3 * np.pi * R, 1 / (0.85 * R)), (0.3 * np.pi * R, 0.0)):
            t += ds_; S.append(t); K.append(k_)
    S = np.array(S); K = np.array(K)
    # rescale curvature so total turning is exactly 2 pi
    tot = np.sum(0.5 * (K[1:] + K[:-1]) * np.diff(S))
    return S, K * (2 * np.pi / tot)


def generate(seed: int, grid: int = 96, half_width: float = 2.0) -> Track:
    W = 2.0 * half_width
    rng = np.random.Generator(np.random.Philox(key=int(seed) & 0xFFFFFFFFFFFFFFFF))
    margin = half_width + WALL + 0.5 + 0.15
    box = (grid - 2 * margin) / W
    rmin = (half_width + INNER_R) / W + 0.03          # tightest centreline radius, widths
    clear = (W + GAP) / W + 0.04                      # clearance, widths
    rmin = max(rmin, 0.5 * clear + 0.03)              # hairpin legs must clear too
    name = "circ" if rng.random() < P["p_circ"] else "kart"
    if name not in _MODELS:
        _MODELS[name] = _model(name)
    mdl = _MODELS[name]
    pre = "k_" if name == "kart" else "c_"
    lo, hi = int(P[pre + "nlo"]), int(P[pre + "nhi"])
    best = None
    small = min(1.0, box / BOX_REF)
    n0 = int(round(rng.integers(lo, max(lo, hi) + 1) * small ** P["n_pow"]))
    gap_mul = small ** P["g_pow"]
    seq = None
    for att in range(MAX_ATTEMPTS):
        if att % GEOM_TRIES == 0 or seq is None:
            n = max(3, n0 - max(0, att - MAX_ATTEMPTS // 2) // 6)
            seq = _sequence(rng, mdl, name, n, rmin)
            if seq is None:
                continue
        prof = _build(rng, mdl, name, seq, rmin, gap_mul)
        if prof is None:
            continue
        p, step = _sample(*prof, DS_W)
        p, ext = _best_rot(p)
        out = (p, step, min(1.0, box / ext))
        p, step, sc = out
        if sc < 1.0:
            mc = _min_clear(p, step)
            rk = np.max(np.abs(prof[1]))
            if sc * mc < clear or sc / max(rk, 1e-9) < rmin or sc < 0.6:
                continue
            p = p * sc
            step *= sc
        else:
            if _min_clear(p, step) < clear:
                continue
        best = p
        break
    if best is None:
        S, K = _oval(box, W, rmin)
        p, step = _sample(S, K, DS_W)
        best, _ = _best_rot(p)
        att = MAX_ATTEMPTS
    mn, mx = best.min(0), best.max(0)
    slack = np.maximum(box - (mx - mn), 0.0)
    off = margin / W + rng.random(2) * slack - mn
    cl = (best + off) * W
    return Track(cl=cl, grid=grid, half_width=half_width, seed=seed, model=name, attempts=att + 1)
