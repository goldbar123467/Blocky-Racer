"""Target-driven procedural track generator in curvature space.

    from engine.trackgen_target import generate
    t = generate(seed, grid=96, half_width=2.0)   # t.cl: (N, 2) closed centreline, tiles

How it works
------------
A lap is a sequence of pieces  S0 C0 S1 C1 ... S(n-1) C(n-1): straights (zero curvature)
and corners (clothoid - arc - clothoid, i.e. curvature eased in and out). All lengths are
in track widths W until the very end.

1. Target. Per seed draw a *character* from the real population: pick a real track's
   aggregate feature vector (kart or F1/road circuit) and jitter it (corner count, angle-
   class shares, straight fraction, longest-straight share, lap length). Only aggregate
   numbers are used, never a track's corner sequence or shape.
2. Initial profile. Draw n corners: angle class from the (smoothed) target shares, then
   (|angle|, radius) from the pooled real corners of that class and category. Signs are
   assigned so the loop turns exactly +360 deg net (the opposite-turning share follows from
   the drawn angles). Straight lengths come from pooled real relative straight lengths,
   scaled to the target straight fraction; one straight becomes the main straight.
3. Linear structure. With angles fixed, every point of the lap is LINEAR in the parameter
   vector q = [L0, s0, L1, s1, ...] (straight lengths and corner scales). Closure is the
   2-row linear constraint C q = 0 (heading closes by construction).
4. Fixed-budget optimisation. A few dozen projected-gradient steps on
       |q - q0|^2_w  +  clearance penalty (non-adjacent parts closer than D)
                     +  box penalty (extent larger than the usable grid box)
   each followed by an active-set projection onto {C q = 0, lo <= q <= hi}.
5. Validate (fit, clearance, radius); up to MAX_TRIES fresh candidates per seed, then a
   safe fallback (a rounded rectangle) so every seed returns a valid track.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WALL, GAP, INNER_R, CLEAR_ARC = 1.25, 2.0, 0.8, 4.0
MAX_TRIES = 8
ANGLE_EDGES = np.array([10.0, 30.0, 75.0, 120.0, 150.0, 1e9])

# Tunable settings (found by the automated search in out/trackgen/target/search.py).
P = dict(
    p_kart=0.6272,         # share of kart-character targets (rest: F1/road character)
    n_jit=0.05286,          # log-normal jitter of the corner count
    circ_n=0.7506,         # corner-count multiplier for circuit targets (shorter laps)
    dir_conc=8.45,        # Dirichlet concentration around the target angle-class shares
    sf_jit=0.0765,         # jitter of the straight fraction
    lap_fill=0.4776,       # lap length cap = lap_fill * B^2 / pitch
    lap_jit=0.15,
    rad_mult=0.6352,        # global multiplier on drawn radii
    w_corner=5.965,        # weight of corner scales in the target pull (vs straights = 1)
    lam=0.05145,            # target pull strength in the descent
    lr=0.35,             # descent step
    iters=40,
    clr_extra=0.1455,      # descent clearance margin over the rule, widths
    smin=0.75,           # min corner scale (also floored by the radius rule)
    lmin=0.5,            # min straight length, widths
    main_boost=0.9429,      # multiplier on the main-straight share
    band=2.349,            # heading band (rad) around the ideal heading when ordering corners
    area_w=0.0,          # weight of the area-reduction (folding) term
    spacing=1.0,         # sample spacing (widths) for the clearance penalty
)


# ----------------------------------------------------------------------------- data
def _load_pools():
    z = np.load(ROOT / "data" / "real_tracks" / "features.npz", allow_pickle=True)
    names = [str(n) for n in z["names"]]
    X, cat = z["X"].astype(float), np.asarray(z["category"]).astype(str)
    col = {n: i for i, n in enumerate(names)}
    toks = json.loads((ROOT / "data" / "real_tracks" / "tokens.json").read_text())["tracks"]
    pools = {}
    for group, cats in (("kart", ("kart",)), ("circ", ("f1", "road"))):
        sel = np.isin(cat, cats)
        corners, rel_straights = [], []
        for t in toks:
            if t["category"] not in cats:
                continue
            ss = [k[1] for k in t["tokens"] if k[0] == "S"]
            if ss:
                m = np.mean(ss)
                rel_straights += [s / m for s in ss]
            for k in t["tokens"]:
                if k[0] != "S" and k[3] is not None:
                    corners.append((abs(k[2]), k[3]))
        corners = np.array(corners)
        bins = np.searchsorted(ANGLE_EDGES, corners[:, 0], side="right") - 1
        pools[group] = dict(
            F=X[sel][:, [col[n] for n in ("n_corners", "frac_kinks", "frac_medium", "frac_ninety",
                                          "frac_sharp", "frac_hairpins", "straight_frac",
                                          "longest_straight_frac", "lap_w")]],
            corners=[corners[bins == b] for b in range(5)],
            rel_straights=np.array(rel_straights),
        )
    return pools


POOLS = _load_pools()


@dataclass
class Track:
    cl: np.ndarray
    grid: int
    half_width: float


# ----------------------------------------------------------------------------- geometry
def _corner_shape(phi: float, R: float, ease: float, m: int):
    """Corner of signed angle phi (rad), arc radius R, clothoid fraction `ease` of the turn
    on each side.  Returns (pts (m,2) at local frame heading 0, start at origin, at unit
    scale), the displacement d (2,), the arc length, and the m sample fractions' arc."""
    a = abs(phi)
    k = 1.0 / R
    te = ease * a  # turning in each clothoid
    le = 2.0 * te / k  # clothoid length (linear curvature ramp 0..k turns k*le/2)
    la = (a - 2.0 * te) / k
    L = 2.0 * le + la
    nf = 48
    s = (np.arange(nf) + 0.5) / nf * L
    kap = np.where(s < le, k * s / max(le, 1e-9),
                   np.where(s > le + la, k * (L - s) / max(le, 1e-9), k))
    ds = L / nf
    th = np.cumsum(kap) * ds - 0.5 * kap * ds
    th *= a / max(th[-1] + 0.5 * kap[-1] * ds, 1e-9)
    th = np.sign(phi) * th
    xy = np.cumsum(np.stack([np.cos(th), np.sin(th)], 1) * ds, 0)
    xy = np.vstack([[0.0, 0.0], xy])
    idx = np.linspace(0, nf, m + 1)[:-1].round().astype(int)
    return xy[idx], xy[-1], L, idx / nf


def _rot(v, th):
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


class Layout:
    """Pieces with fixed angles; positions linear in q = [L0, s0, L1, s1, ...]."""

    def __init__(self, phis, radii, ease, theta0):
        n = len(phis)
        self.n = n
        head = theta0 + np.concatenate([[0.0], np.cumsum(phis)[:-1]])  # heading at S_i start
        self.u = np.stack([np.cos(head), np.sin(head)], 1)
        self.cshape, self.cdisp, self.carc, self.cfrac = [], np.zeros((n, 2)), np.zeros(n), []
        for i in range(n):
            pts, d, L, fr = _corner_shape(phis[i], radii[i], ease[i], 6)
            self.cshape.append(_rot(pts, head[i]))
            self.cdisp[i] = _rot(d, head[i])
            self.carc[i] = L
            self.cfrac.append(fr)
        cols = np.zeros((2, 2 * n))
        cols[:, 0::2] = self.u.T
        cols[:, 1::2] = self.cdisp.T
        self.C = cols
        arc = np.zeros(2 * n)
        arc[0::2] = 1.0
        arc[1::2] = self.carc
        self.arcc = arc

    def samples(self, q, spacing=0.8):
        """Linear map: returns M (P, 2, 2n) and arc map A (P, 2n) for points at about
        `spacing` widths along the current q."""
        n = self.n
        piece, local, alocal = [], [], []
        for i in range(n):
            k = max(1, int(math.ceil(q[2 * i] / spacing)))
            t = np.arange(k) / k
            piece += [2 * i] * k
            loc = np.zeros((k, 2, 2 * n))
            loc[:, :, 2 * i] = t[:, None] * self.u[i][None]
            al = np.zeros((k, 2 * n))
            al[:, 2 * i] = t
            local.append(loc)
            alocal.append(al)
            m = len(self.cshape[i])
            piece += [2 * i + 1] * m
            loc = np.zeros((m, 2, 2 * n))
            loc[:, :, 2 * i + 1] = self.cshape[i]
            al = np.zeros((m, 2 * n))
            al[:, 2 * i + 1] = self.cfrac[i] * self.carc[i]
            local.append(loc)
            alocal.append(al)
        piece = np.array(piece)
        mask = (np.arange(2 * n)[None, :] < piece[:, None]).astype(float)
        M = mask[:, None, :] * self.C[None] + np.concatenate(local)
        A = mask * self.arcc[None] + np.concatenate(alocal)
        return M, A

    def dense(self, q, N):
        """Even-ish dense polyline of N points (widths) by integrating the profile."""
        n = self.n
        lens = q * self.arcc
        total = lens.sum()
        s = (np.arange(N) + 0.0) / N * total
        ends = np.cumsum(lens)
        starts = ends - lens
        pidx = np.searchsorted(ends, s, side="right").clip(0, 2 * n - 1)
        out = np.zeros((N, 2))
        startpos = np.vstack([[0.0, 0.0], np.cumsum((self.C * q[None]).T, 0)[:-1]])
        for k in range(2 * n):
            sel = pidx == k
            if not sel.any():
                continue
            t = (s[sel] - starts[k]) / max(lens[k], 1e-9)
            i = k // 2
            if k % 2 == 0:
                out[sel] = startpos[k] + (t * q[k])[:, None] * self.u[i]
            else:
                pts, _, _, _ = self._fine[i]
                f = t * (len(pts) - 1)
                j = np.floor(f).astype(int).clip(0, len(pts) - 2)
                w = (f - j)[:, None]
                out[sel] = startpos[k] + q[k] * ((1 - w) * pts[j] + w * pts[j + 1])
        return out, total

    def prepare_fine(self, phis, radii, ease, theta0):
        head = theta0 + np.concatenate([[0.0], np.cumsum(phis)[:-1]])
        self._fine = []
        for i in range(self.n):
            pts, d, L, fr = _corner_shape(phis[i], radii[i], ease[i], 48)
            pts = np.vstack([pts, d[None]])
            self._fine.append((_rot(pts, head[i]), None, L, fr))


def _project(q, C, w, lo, hi, iters=8):
    q = np.clip(q, lo, hi)
    free = np.ones(len(q), bool)
    for _ in range(iters):
        b = -(C @ q)
        if not free.any():
            break
        Cf = C[:, free]
        winv = 1.0 / w[free]
        G = (Cf * winv) @ Cf.T + 1e-9 * np.eye(2)
        lam = np.linalg.solve(G, b)
        q[free] += winv * (Cf.T @ lam)
        viol = (q < lo - 1e-9) | (q > hi + 1e-9)
        if not viol.any():
            break
        q = np.clip(q, lo, hi)
        free &= ~viol
    return q


# ----------------------------------------------------------------------------- target
def _draw_target(rng, B, pitch, shrink=1.0):
    kart = rng.random() < P["p_kart"]
    pool = POOLS["kart" if kart else "circ"]
    f = pool["F"][rng.integers(len(pool["F"]))]
    n_c, fracs, sf, lsf, lap = f[0], f[1:6], f[6], f[7], f[8]
    cap = max(P["lap_fill"] * B * B / pitch, 3.5 * B)  # second term only binds on small grids
    n = n_c * math.exp(P["n_jit"] * rng.standard_normal())
    lap_t = min(lap, cap) * math.exp(P["lap_jit"] * rng.standard_normal())
    if not kart:
        n *= P["circ_n"]
    lap_t = float(np.clip(lap_t, 0.35 * cap, cap)) * shrink
    n_max = max(4, int(lap_t / 6.0))
    n = int(np.clip(round(n), 4, min(18, n_max)))
    shares = rng.dirichlet(P["dir_conc"] * (np.asarray(fracs) + 0.04))
    sf = float(np.clip(sf + P["sf_jit"] * rng.standard_normal(), 0.12, 0.85))
    return dict(kart=kart, pool=pool, n=n, shares=shares, sf=sf, lsf=float(lsf), lap=lap_t)


def _draw_profile(rng, tg, rmin, rmax):
    pool, n = tg["pool"], tg["n"]
    bins = rng.choice(5, size=n, p=tg["shares"])
    ang = np.zeros(n)
    rad = np.zeros(n)
    for i, b in enumerate(bins):
        c = pool["corners"][b]
        a, r = c[rng.integers(len(c))]
        ang[i] = a * math.exp(0.08 * rng.standard_normal())
        rad[i] = r * P["rad_mult"] * math.exp(0.15 * rng.standard_normal())
    ang = np.radians(np.clip(ang, 12.0, 230.0))
    rad = np.clip(rad, rmin, rmax)
    A = ang.sum()
    two_pi = 2.0 * math.pi
    if A < two_pi + 0.2:
        ang *= (two_pi + 0.2) / A
        A = ang.sum()
    # signs: negatives sum to about (A - 2pi)/2, then rescale positives for exact closure
    target_neg = 0.5 * (A - two_pi)
    sign = np.ones(n)
    neg = 0.0
    for i in rng.permutation(n):
        if neg + ang[i] <= target_neg + 0.15 and ang[i] < math.radians(200):
            sign[i] = -1.0
            neg += ang[i]
    pos = ang[sign > 0].sum()
    ang[sign > 0] *= (two_pi + neg) / pos
    phis = sign * ang
    # order: keep the cumulative heading within a band around the ideal 2 pi k / n
    order, rem, h = [], list(rng.permutation(n)), 0.0
    band = P["band"]
    for k in range(n):
        ideal = two_pi * (k + 1) / n
        dev = np.array([abs(h + phis[j] - ideal) for j in rem])
        ok = np.nonzero(dev <= band)[0]
        pick = ok[0] if len(ok) else int(dev.argmin())
        j = rem.pop(int(pick))
        order.append(j)
        h += phis[j]
    phis, ang, rad = phis[order], ang[order], rad[order]
    # straights
    rs = pool["rel_straights"][rng.integers(len(pool["rel_straights"]), size=n)]
    rs = rs * np.exp(0.2 * rng.standard_normal(n))
    corner_arc = (rad * np.abs(phis) * 1.15).sum()  # rough arc incl. easing
    total = max(tg["lap"] * tg["sf"], 0.5 * n)
    main = rng.integers(n)
    rs = rs / rs.sum()
    lsf = min(0.45, tg["lsf"] * P["main_boost"])
    lengths = rs * total
    lengths[main] = max(lengths[main], lsf * (total + corner_arc))
    lengths *= total / lengths.sum() if lengths.sum() > total * 1.3 else 1.0
    ease = rng.uniform(0.15, 0.35, size=n)
    return phis, rad, ease, lengths


# ----------------------------------------------------------------------------- optimise
def _attempt(rng, grid, hw, k=0):
    W = 2.0 * hw
    margin = hw + WALL + 0.5
    B = (grid - 2.0 * margin) / W - 0.15  # usable box, widths
    rule_clear = (W + GAP) / W
    D = rule_clear + P["clr_extra"]
    rmin = max((hw + INNER_R) / W + 0.06, 0.5 * D + 0.02)
    rmax = max(rmin * 1.5, 0.22 * B)
    pitch = D + 0.6
    tg = _draw_target(rng, B, pitch, 0.85 ** max(0, k - 3))
    phis, rad, ease, lengths = _draw_profile(rng, tg, rmin, rmax)
    n = len(phis)
    theta0 = rng.uniform(0, 2 * math.pi)
    lay = Layout(phis, rad, ease, theta0)
    q0 = np.zeros(2 * n)
    q0[0::2] = lengths
    q0[1::2] = 1.0
    w = np.ones(2 * n)
    w[1::2] = P["w_corner"] * lay.carc / max(lay.carc.mean(), 1e-9)
    lo = np.zeros(2 * n)
    hi = np.zeros(2 * n)
    lo[0::2] = P["lmin"]
    hi[0::2] = 4.0 * B
    lo[1::2] = np.maximum(P["smin"], rmin / rad)
    hi[1::2] = np.maximum(lo[1::2], np.minimum(1.6, rmax / rad))
    q = _project(q0.copy(), lay.C, w, lo, hi)
    # uniform rescale (a similarity: closure is kept) until the shape fits the box
    for _ in range(3):
        M, A = lay.samples(q, 2.0)
        X = M @ q
        ext = min((_rot(X, a).max(0) - _rot(X, a).min(0)).max()
                  for a in np.linspace(0, math.pi / 2, 6, endpoint=False))
        if ext <= B * 0.97:
            break
        q = _project(q * (B * 0.95 / ext), lay.C, w, lo, hi)
    q0 = q.copy()
    for it in range(P["iters"]):
        if it % 8 == 0:
            M, A = lay.samples(q, P["spacing"])
        X = M @ q  # (P, 2)
        s = A @ q
        lap = (q * lay.arcc).sum()
        ds = np.abs(s[:, None] - s[None, :])
        ds = np.minimum(ds, lap - ds)
        diff = X[:, None, :] - X[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + 1e-9
        viol = (ds > CLEAR_ARC) & (dist < D)
        g = P["lam"] * w * (q - q0)
        cost = 0.0
        if viol.any():
            i, j = np.nonzero(np.triu(viol))
            v = D - dist[i, j]
            cost += (v ** 2).sum()
            un = diff[i, j] / dist[i, j][:, None]  # direction i <- j
            # d(dist)/dq = un . (M_i - M_j)
            dd = np.einsum("pc,pcq->pq", un, M[i] - M[j])
            g -= (v[:, None] * dd).sum(0)
        # box: best of 8 rotations, penalise extent beyond B
        best = None
        for a in np.linspace(0, math.pi / 2, 8, endpoint=False):
            Y = _rot(X, a)
            ext = Y.max(0) - Y.min(0)
            e = np.maximum(ext - B, 0.0)
            sc = (e ** 2).sum() + 1e-3 * ext.max()
            if best is None or sc < best[0]:
                best = (sc, a, Y, e)
        _, a, Y, e = best
        if e.max() > 0:
            cost += (e ** 2).sum()
            Mr = np.stack([np.cos(a) * M[:, 0] - np.sin(a) * M[:, 1],
                           np.sin(a) * M[:, 0] + np.cos(a) * M[:, 1]], 1)
            for c in range(2):
                if e[c] > 0:
                    imax, imin = Y[:, c].argmax(), Y[:, c].argmin()
                    g += 2.0 * e[c] * (Mr[imax, c] - Mr[imin, c])
        if P["area_w"] > 0:
            # pull the enclosed area down (folds the layout) until clearance stops it
            Xn, Xp = np.roll(X, -1, 0), np.roll(X, 1, 0)
            dA = 0.5 * np.stack([Xn[:, 1] - Xp[:, 1], Xp[:, 0] - Xn[:, 0]], 1)
            g += P["area_w"] * 4.0 * math.pi / lap ** 2 * np.einsum("pc,pcq->q", dA, M)
        elif cost == 0.0 and it > 2:
            break
        gn = np.abs(g).max()
        step = P["lr"] * g / max(gn, 1.0)
        q = _project(q - step / np.sqrt(w), lay.C, w, lo, hi)
    return lay, q, phis, rad, ease, theta0, B, margin, rule_clear, rmin


def _finish(lay, q, phis, rad, ease, theta0, B, margin, rule_clear, grid, hw, rng):
    W = 2.0 * hw
    lay.prepare_fine(phis, rad, ease, theta0)
    lap = (q * lay.arcc).sum()
    N = int(max(256, min(1024, round(lap * W / 0.9))))
    pts, _ = lay.dense(q, N)
    # distribute the tiny closure residual
    end = (lay.C @ q)
    pts = pts - np.outer(np.arange(N) / N, end)
    # rotation with smallest box
    best = None
    for a in np.linspace(0, math.pi, 24, endpoint=False):
        Y = _rot(pts, a)
        ext = (Y.max(0) - Y.min(0)).max()
        if best is None or ext < best[0]:
            best = (ext, Y)
    Y = best[1]
    ext = Y.max(0) - Y.min(0)
    if ext.max() > B + 0.1:
        return None
    if rng.random() < 0.5:
        Y[:, 0] = -Y[:, 0]
    cl = (Y - Y.min(0)) * W
    slack = (grid - 2 * margin) - ext * W
    cl += margin + rng.uniform(0.15, 0.85, size=2) * np.maximum(slack, 0)
    if cl.min() < margin + 1e-6 or cl.max() > grid - margin - 1e-6:
        return None
    # clearance on a subsample of the dense line (widths)
    step = max(1, int(round(0.35 * N / lap)))
    sub = Y[::step]
    s = np.arange(len(sub)) * step * lap / N
    ds = np.abs(s[:, None] - s[None, :])
    ds = np.minimum(ds, lap - ds)
    dist = np.sqrt(((sub[:, None] - sub[None]) ** 2).sum(-1))
    if (dist[ds > CLEAR_ARC + 0.25] < rule_clear + 0.06).any():
        return None
    return cl


def _fallback(grid, hw, rng):
    margin = hw + WALL + 0.5
    lo, hi = margin + 0.5, grid - margin - 0.5
    r = 0.25 * (hi - lo)
    t = np.linspace(0, 2 * math.pi, 512, endpoint=False)
    cx = cy = 0.5 * (lo + hi)
    h = 0.5 * (hi - lo) - r
    x = cx + np.clip(np.cos(t) * 2 * h, -h, h) + r * np.cos(t)
    y = cy + np.clip(np.sin(t) * 2 * h, -h, h) + r * np.sin(t)
    return np.stack([x, y], 1)


def generate(seed: int, grid: int = 96, half_width: float = 2.0) -> Track:
    rng = np.random.Generator(np.random.Philox(key=int(seed)))
    for k in range(MAX_TRIES):
        res = _attempt(rng, grid, half_width, k)
        cl = _finish(*res[:-1], grid, half_width, rng)
        if cl is not None:
            return Track(cl=cl, grid=grid, half_width=half_width)
    return Track(cl=_fallback(grid, half_width, rng), grid=grid, half_width=half_width)
